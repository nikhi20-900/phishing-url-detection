"""Frozen-byte preflight tests: fictional bytes except read-only repo hash replay."""
import errno
import os
import shutil
import sys
from pathlib import Path

import pytest

from experiments.phase7.external.qualification import verify_issue42_frozen_assets as v
from experiments.phase7.external.qualification.common import AuditError, canonical_json, decode_json, digest


def asset(path="file.bin", payload=b"fictional", scope="repository"):
    return v.Asset(scope, path, digest(payload))


def write(root, path, content=b"fictional"):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def statuses(results):
    return {r["path"]: r["status"] for r in results}


def test_frozen_plan_exact_inventory_and_derived_split_locks():
    plan = v.plan_from_frozen_metadata()
    assert len(plan) == 49
    assert sum(a.scope == "repository" for a in plan) == 38
    assert sum(a.scope == "restricted" for a in plan) == 11
    expected = {(a.scope,a.path):a.sha256 for a in plan}
    lock = decode_json((v.ROOT / v.LOCK).read_bytes())
    for row in lock["historical_dataset_inventory"]:
        assert expected["repository",row["path"]] == row["sha256"]
    for name, sha in lock["source_sha256"].items():
        assert expected["restricted",f"issue37-sources/{name}"] == sha
    assert expected["restricted","issue37/fresh_external_benchmark.csv"] == lock["benchmark_sha256"]
    assert expected["restricted","issue35/rf_extractor_phase7.joblib"] == lock["model_sha256"]["extractor_random_forest"]
    parity = decode_json((v.ROOT / v.PARITY).read_bytes())
    for name, row in parity["splits"].items():
        assert expected["restricted",f"issue33/{name}.csv"] == row["output_sha256"]


def test_actual_repo_byte_integrity_normal_cli_without_restricted_assets(monkeypatch,capsys):
    # The repo files are streamed as bytes only, not decoded/scored/deserialized.
    monkeypatch.setattr(sys,"argv",["verify"])
    with pytest.raises(SystemExit) as exc:
        v.main()
    assert exc.value.code == 3
    io = capsys.readouterr()
    outcome = decode_json(io.out.encode())
    assert outcome["counts"] == {"MATCH":38,"NOT_SUPPLIED":11}
    assert not outcome["all_required_bytes_matched"]
    assert outcome["real_activation_authorized"] is False
    assert outcome["qualified_dataset"] is False and outcome["real_admissions"] == 0
    assert all(x.startswith("BLOCKED") for x in outcome["real_gates"].values())
    assert "blocked" in io.err


def test_fixture_bytes_match_mismatch_missing_and_not_supplied(tmp_path):
    repo = tmp_path/"repo"; repo.mkdir()
    write(repo,"folder/exact.bin")
    write(repo,"wrong.bin",b"not expected")
    plan = [asset("folder/exact.bin"),asset("wrong.bin"),asset("missing.bin"),
            asset("held.bin",scope="restricted")]
    got = v.compare_assets(plan,repo)
    assert statuses(got) == {"folder/exact.bin":"MATCH","wrong.bin":"MISMATCH",
                             "missing.bin":"MISSING","held.bin":"NOT_SUPPLIED"}
    assert (repo/"wrong.bin").read_bytes() == b"not expected"
    assert got == v.compare_assets(plan,repo)
    assert all(r["observed_sha256"] is None for r in got if r["status"] in {"MISSING","NOT_SUPPLIED"})


def test_all_matching_test_only_plan_still_blocks_real_release(tmp_path,monkeypatch,capsys):
    repo,restricted = tmp_path/"repo",tmp_path/"restricted"
    write(repo,"model.joblib",b"fictional model bytes")
    write(restricted,"held.csv",b"fictional archive bytes")
    plan = (asset("model.joblib",b"fictional model bytes"),asset("held.csv",b"fictional archive bytes","restricted"))
    monkeypatch.setattr(v,"ROOT",repo)
    monkeypatch.setattr(v,"plan_from_frozen_metadata",lambda:plan)
    monkeypatch.setattr(sys,"argv",["verify","--restricted-root",str(restricted)])
    v.main()
    result = decode_json(capsys.readouterr().out.encode())
    assert result["counts"] == {"MATCH":2}
    assert result["all_required_bytes_matched"] is True
    assert result["qualification_status"] == "BLOCKED_ACTIVATION"
    assert result["real_activation_authorized"] is False and result["qualified_dataset"] is False


@pytest.mark.parametrize("value", ["/private.bin","../private.bin","dir/../secret",
                                   "dir//file","dir/./file","dir\\file","","." ,"file/"])
def test_bad_locked_paths_rejected(tmp_path,value):
    with pytest.raises(AuditError):
        v.compare_assets([asset(value)],tmp_path)


@pytest.mark.parametrize("kind",["duplicate","bad_hash","bad_scope"])
def test_bad_plan_rejected(tmp_path,kind):
    a = asset()
    plan = {"duplicate":[a,a],"bad_hash":[v.Asset("repository","x","wrong")],
            "bad_scope":[asset(scope="arbitrary")]}[kind]
    with pytest.raises(AuditError):
        v.compare_assets(plan,tmp_path)


@pytest.mark.parametrize("kind",["leaf_symlink","nested_symlink","root_symlink","root_ancestor_symlink",
                                 "directory","fifo"])
def test_no_symlink_traversal_or_special_files(tmp_path,kind):
    outside = tmp_path/"outside"
    real = write(outside,"file.bin")
    root = tmp_path/"repo"
    root.mkdir()
    path = "file.bin"
    if kind == "leaf_symlink":
        (root/path).symlink_to(real)
    elif kind == "nested_symlink":
        (root/"nested").symlink_to(outside,target_is_directory=True)
        path = "nested/file.bin"
    elif kind == "root_symlink":
        root.rmdir()
        root.symlink_to(outside,target_is_directory=True)
    elif kind == "root_ancestor_symlink":
        (root/"nested").symlink_to(outside,target_is_directory=True)
        root = root/"nested"/"child"
        write(outside,"child/file.bin")
    elif kind == "directory":
        (root/path).mkdir()
    else:
        os.mkfifo(root/path)
    result = v.compare_assets([asset(path)],root)
    assert result[0]["status"] == "UNSAFE_PATH"
    assert result[0]["observed_sha256"] is None


@pytest.mark.parametrize("kind",["changed_bytes","same_byte_replacement","directory_replacement",
                                 "missing_then_present","present_then_missing"])
def test_mutations_between_complete_scans_fail_closed(tmp_path,monkeypatch,kind):
    root = tmp_path/"repo"; root.mkdir()
    file = root/"file.bin"
    if kind != "missing_then_present":
        write(root,"file.bin")
    original = v._scan
    calls = 0
    def scan(rows,path):
        nonlocal calls
        outcome = original(rows,path)
        if path == root:
            calls += 1
            if calls == 1:
                if kind == "changed_bytes":
                    file.write_bytes(b"changed")
                elif kind == "same_byte_replacement":
                    replacement = write(root,"replacement.bin")
                    assert not os.path.samefile(replacement,file)
                    replacement.replace(file)
                elif kind == "directory_replacement":
                    old = root.with_name("old")
                    root.rename(old)
                    shutil.copytree(old,root)
                elif kind == "missing_then_present":
                    write(root,"file.bin")
                else:
                    file.unlink()
        return outcome
    monkeypatch.setattr(v,"_scan",scan)
    result = v.compare_assets([asset()],root)
    assert result[0]["status"] == "CHANGED" and result[0]["observed_sha256"] is None


def test_change_during_stream_detected(tmp_path,monkeypatch):
    f = write(tmp_path,"file.bin",b"ab"*100)
    original = os.read
    changed = False
    def read(fd,n):
        nonlocal changed
        data = original(fd,n)
        if data and not changed:
            changed = True
            f.write_bytes(b"cd"*100)
        return data
    monkeypatch.setattr(v.os,"read",read)
    fd = v._open_root(tmp_path)
    try:
        result,_ = v._read_file(fd,("file.bin",))
    finally:
        os.close(fd)
    assert result.status == "CHANGED"


def test_bounded_stream_and_missing_asset(tmp_path):
    write(tmp_path,"big.bin",b"123456")
    fd = v._open_root(tmp_path)
    try:
        assert v._read_file(fd,("big.bin",),limit=5)[0].status == "RESOURCE_LIMIT"
        assert v._read_file(fd,("missing",))[0].status == "MISSING"
        assert v._read_file(fd,("big.bin",),limit=6)[0].observed_sha256 == digest(b"123456")
    finally:
        os.close(fd)


def test_unreadable_is_not_missing(monkeypatch,tmp_path):
    original = v.os.open
    write(tmp_path,"file.bin")
    def open_(path,*args,**kwargs):
        if path == "file.bin":
            raise PermissionError(errno.EACCES,"fixture permission")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(v.os,"open",open_)
    assert v.compare_assets([asset()],tmp_path)[0]["status"] == "UNREADABLE"


def test_anchor_hash_before_parsing_and_no_symlink(tmp_path,monkeypatch):
    raw = canonical_json({"fixture":True})
    p = write(tmp_path,"anchor.json",raw)
    assert v._anchors(tmp_path,"anchor.json",digest(raw)) == {"fixture":True}
    p.write_bytes(b"not-json")
    def forbidden(*args):
        pytest.fail("untrusted anchor must not be parsed")
    monkeypatch.setattr(v,"decode_json",forbidden)
    with pytest.raises(AuditError,match="anchor"):
        v._anchors(tmp_path,"anchor.json",digest(raw))
    p.unlink()
    p.symlink_to(write(tmp_path,"other.json",raw))
    with pytest.raises(AuditError,match="anchor"):
        v._anchors(tmp_path,"anchor.json",digest(raw))


@pytest.mark.parametrize("kind",["model","psl","history_count","history_residual","parity","training"])
def test_cross_anchor_disagreement_fails_closed(monkeypatch,kind):
    actual = v._anchors
    def fake(root,path,expected):
        x = actual(root,path,expected)
        if path == v.LOCK:
            if kind == "model":
                x["model_sha256"]["E0"] = "0"*64
            elif kind == "psl":
                x["source_sha256"]["public_suffix_list.dat"] = "0"*64
            elif kind == "history_count":
                x["historical_dataset_inventory"].pop()
            elif kind == "history_residual":
                x["historical_dataset_inventory"][0]["unresolved_urls"] += 1
        if path == v.PARITY and kind == "parity":
            x["splits"]["internal_test"]["input_sha256"] = "0"*64
        if path == v.TRAINING and kind == "training":
            x["splits_used"]["train"]["output_sha256"] = "0"*64
        return x
    monkeypatch.setattr(v,"_anchors",fake)
    with pytest.raises(AuditError):
        v.plan_from_frozen_metadata()


@pytest.mark.parametrize("root_kind",["same","child","parent"])
def test_restricted_root_disjoint_from_checkout(tmp_path,monkeypatch,root_kind):
    repo = tmp_path/"repo"
    repo.mkdir()
    monkeypatch.setattr(v,"ROOT",repo)
    root = {"same":repo,"child":repo/"private","parent":tmp_path}[root_kind]
    with pytest.raises(AuditError,match="separate"):
        v.inspect(root)


def test_plan_changes_block_report(tmp_path,monkeypatch):
    repo = tmp_path/"repo"
    write(repo,"file.bin")
    monkeypatch.setattr(v,"ROOT",repo)
    plans = iter([(asset(),),(asset(payload=b"changed"),)])
    monkeypatch.setattr(v,"plan_from_frozen_metadata",lambda:next(plans))
    with pytest.raises(AuditError,match="changed"):
        v.inspect()
