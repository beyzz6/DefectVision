"""Bind the frozen DefectVision deliveries to all six real UI profiles.
No inference, evaluation, or source-file edits. Run from the project root.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from datetime import datetime
import zipfile

from app.presentation_data import METHOD_RUNS, ROBUST_CONDITIONS, STAGE_ORDER, profile_key

REPORT_DIR = "reports/results/data_evaluation"
CLEAN_STAGE_SHA = "4fd64f375984b20283bd9f13914e887fb6e1015e73fde5307416e0a429041374"
NAMES = {"manifest.csv", "ground_truth.jsonl", "predictions.jsonl",
         "predictions_roi.jsonl", "run_meta.json", "summary.csv", "stage_index.csv"}
EVIDENCE = ("01_TP_90100059.svg", "02_TP_90100009.svg",
            "03_FP_90100059.svg", "04_FN_90100010.svg")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jsonl_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def records(rows):
    result = {}
    for row in rows:
        key = row["sample_id"]
        if not key or key in result:
            raise ValueError("Eksik veya tekrarlanan sample_id: " + str(key))
        result[key] = row
    return result


def rel_member(value):
    raw = str(value).replace("\\", "/")
    p = PurePosixPath(raw)
    if not p.parts or p.is_absolute() or ".." in p.parts or ":" in raw:
        raise ValueError("Guvenli goreli yol degil: " + raw)
    return Path(*p.parts)


def extract_archive(archive, dest):
    """Extract verified archive to a new directory, never overwrite files."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".unpack-", dir=dest.parent))
    try:
        seen = set()
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                path = rel_member(member.filename)
                key = path.as_posix().casefold()
                if key in seen or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Tekrarlanan veya sembolik ZIP uyesi: " + member.filename)
                seen.add(key)
                target = temp / path
                if member.is_dir() or member.filename.endswith("\\"):
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, target.open("xb") as out:
                        shutil.copyfileobj(src, out)
        temp.rename(dest)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def report_records(root):
    def get(name):
        return read_json(root / REPORT_DIR / (name + "_2026-12-18.json"))
    return {k: get(k) for k in ("test_delivery", "classical_clean_test",
            "yolo_clean_test_check", "robustness_posix_inputs",
            "robustness_result_check", "robustness_delivery_check")}


def archive_specs(reports):
    test = reports["test_delivery"]
    return {
        test["full_data"]["source_archive_sha256"]: "raw",
        test["packages"]["DefectVision_frozen_metadata.zip"]["sha256"]: "metadata",
        test["packages"]["DefectVision_YOLO_full_frozen.zip"]["sha256"]: "metadata_full",
        reports["classical_clean_test"]["archive_sha256"]: "clean_classical",
        reports["yolo_clean_test_check"]["archive_sha256"]: "clean_yolo",
        reports["robustness_posix_inputs"]["hashes"]["archive_sha256"]: "robust_inputs",
        reports["robustness_result_check"]["archive_sha256"]: "robust_results",
        reports["robustness_delivery_check"]["classical_archive_sha256"]: "robust_stages",
        CLEAN_STAGE_SHA: "clean_stages",
    }


def unpack_deliveries(root, archive_locations, reports):
    specs = archive_specs(reports)
    for location in archive_locations:
        location = Path(location).expanduser().resolve()
        if not location.exists():
            print("ZIP konumu bulunamadi:", location)
            continue
        archives = [location] if location.is_file() else sorted(location.glob("*.zip"))
        for archive in archives:
            if archive.suffix.lower() != ".zip":
                continue
            kind = specs.get(digest(archive))
            if kind:
                dest = root / "artifacts/ui_delivery" / kind
                extract_archive(archive, dest)
                print("Dogrulanmis ZIP:", archive.name, "->", dest.relative_to(root))


class FileIndex:
    def __init__(self, roots, hints=()):
        self.files = {name: [] for name in NAMES}
        self.image_roots = []
        self.hashes = {}
        for root in dict.fromkeys(Path(p).resolve() for p in roots if p):
            if not root.is_dir():
                continue
            for directory, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in {".git", ".venv", "__pycache__"})
                directory = Path(directory)
                if directory.name == "PCBData":
                    self.image_roots.append(directory)
                for name in sorted(set(files) & NAMES):
                    self.files[name].append(directory / name)
        for path in hints:
            path = Path(path).expanduser().resolve()
            if path.is_file() and path.name in self.files:
                self.files[path.name].insert(0, path)
            elif path.is_dir():
                self.image_roots.insert(0, path)

    def matches(self, name, sha, preferred=None):
        candidates = ([preferred] if preferred and preferred.is_file() else []) + self.files[name]
        for path in dict.fromkeys(candidates):
            if path not in self.hashes:
                self.hashes[path] = digest(path)
            if self.hashes[path] == sha:
                yield path

    def find(self, name, sha, label, preferred=None):
        path = next(self.matches(name, sha, preferred), None)
        if path is not None:
            return path
        raise ValueError("Eksik/dogrulanamayan " + label + " (" + name + ", SHA256 " + sha + ")")


def image_root(manifest_path, manifest, candidates):
    rows = list(manifest.values())
    # Robustness image paths are relative to the package root; the clean
    # manifest resolves under the original PCBData directory.
    refs = [rel_member(row[k]) for row in rows for k in ("reference_path", "test_path")]
    for candidate in dict.fromkeys([*candidates, manifest_path.parent, *manifest_path.parents]):
        if all((candidate / ref).is_file() for ref in refs):
            return candidate
    raise ValueError("Referans/test goruntuleri eksik veya veri koku uyusmuyor: " + str(manifest_path))


def check_predictions(path, method, condition, scope):
    predictions = records(jsonl_rows(path))
    if set(predictions) != scope or any(
        r.get("method") != method or r.get("condition") != condition
        or r.get("split") != "test" or r.get("is_mock") is not False
        or r.get("status", "ok") in ("error", "failed")
        for r in predictions.values()
    ):
        raise ValueError("Tahmin kapsam/yontem hatasi: " + str(path))


def check_gt(path, scope, expected):
    gt = records(jsonl_rows(path))
    if not scope <= gt.keys() or any(gt[i].get("is_mock") is not False for i in scope):
        raise ValueError("GT kapsam hatasi: " + str(path))
    if sum(len(gt[i]["boxes"]) for i in scope) != expected:
        raise ValueError("GT kutu sayisi hatasi: " + str(path))


def stage_binding(index_path, scope, require_evidence=False):
    rows = csv_rows(index_path)
    by_id = {}
    for row in rows:
        by_id.setdefault(row["sample_id"], []).append(row["stage"])
    if len(rows) != 15 or len(by_id) != 3 or not set(by_id) <= scope:
        raise ValueError("Stage kapsami beklenen 3 ornek / 15 kayit degil")
    if any(sorted(stages) != sorted(STAGE_ORDER) for stages in by_id.values()):
        raise ValueError("Stage sira/kapsam hatasi")
    for directory in (index_path.parent.parent, index_path.parent):
        if all((directory / rel_member(r["path"])).is_file() for r in rows):
            if not require_evidence or all((directory / n).is_file() for n in EVIDENCE):
                return directory
    raise ValueError("Stage veya hata kaniti gorsel dosyalari eksik")


def bind_profiles(root, reports, index):
    d = reports["test_delivery"]["full_data"]
    c = reports["classical_clean_test"]
    y = reports["yolo_clean_test_check"]
    ri = reports["robustness_posix_inputs"]
    rr = reports["robustness_result_check"]
    rs = reports["robustness_delivery_check"]["payload_sha256"]["classical"]
    payload = rr["payload_sha256"]
    prefix = "evaluations_real_2c9c2feb/"
    find = index.find
    meta = find("run_meta.json", payload[prefix + "combined/run_meta.json"], "birlesik ROI metadata")
    info = read_json(meta)
    if (info.get("paired_results_verified") is not True or info.get("status") != "complete"
            or info.get("is_mock") is not False):
        raise ValueError("Birlesik ROI metadata tamamlanmis gercek sonuc degil")
    summary = find("summary.csv", payload[prefix + "combined/summary.csv"], "birlesik ROI summary")
    manifest_file = find("manifest.csv", d["manifest_sha256"], "1500-ID donmus manifest")
    gt = find("ground_truth.jsonl", d["ground_truth_sha256"], "donmus GT")
    manifest = records(csv_rows(manifest_file))
    scope = {i for i, r in manifest.items() if r["split"] == "test"}
    if len(manifest) != 1500 or len(scope) != 500:
        raise ValueError("Temiz test manifest kapsami hatali")
    clean_root = image_root(manifest_file, {i: manifest[i] for i in scope}, index.image_roots)
    check_gt(gt, scope, 3140)
    yolo = find("predictions.jsonl", y["payload_sha256"]["predictions.jsonl"], "temiz YOLO")
    check_predictions(yolo, "yolo", "clean", scope)
    stage_path = stage_root = None
    for candidate in index.files["stage_index.csv"]:
        if candidate.parent.parent.name != "final_test_evidence":
            continue
        try:
            stage_root = stage_binding(candidate, scope, require_evidence=True)
            stage_path = candidate
            break
        except ValueError:
            continue
    if stage_path is None:
        raise ValueError("beyza_classical_final_stages_v2.zip: 15 stage + 4 SVG kanit eksik")
    profiles = {}
    common = dict(data_root=clean_root, manifest_path=manifest_file, gt_path=gt,
                  yolo_path=yolo, metadata_path=meta, summary_path=summary,
                  stage_path=stage_path, stage_root=stage_root)
    for method, run in METHOD_RUNS.items():
        pred = find("predictions.jsonl", c["payload_sha256"][run + "/predictions.jsonl"], "temiz " + method)
        check_predictions(pred, method, "clean", scope)
        profiles[profile_key("clean", method)] = dict(common, classical_path=pred)
        print("clean", method, ": 500/500/500, GT 3140, images OK")
    selected = set(ri["selected_ids"])
    if len(selected) != 50 or not selected <= scope:
        raise ValueError("Dayaniklilik sabit ID listesi hatali")
    for condition in ROBUST_CONDITIONS:
        source = next(r for r in ri["conditions"] if r["condition"] == condition)
        manifest_file = find("manifest.csv", source["manifest_sha256"], condition + " manifest")
        gt = find("ground_truth.jsonl", source["ground_truth_sha256"], condition + " GT",
                  preferred=manifest_file.parent / "ground_truth.jsonl")
        manifest = records(csv_rows(manifest_file))
        if set(manifest) != selected or any(r["split"] != "test" for r in manifest.values()):
            raise ValueError("Dayaniklilik ID kapsam hatasi: " + condition)
        data_root = image_root(manifest_file, manifest, index.image_roots)
        check_gt(gt, selected, 300)
        slug = condition.replace("_", "-")
        classical_run = "robustness-K3-closing-" + slug + "-v1"
        yolo_run = "yolo11n_robust_001-" + condition
        expected_runs = {"classical": classical_run, "yolo": yolo_run}
        actual_runs = {r["prediction_kind"]: r["experiment_id"] for r in info["evaluations"]
                       if r.get("condition") == condition}
        if actual_runs != expected_runs:
            raise ValueError("Metadata kosu eslesmesi hatali: " + condition)
        def roi(run):
            return find("predictions_roi.jsonl", payload[prefix + "_prepared/" + run + "/predictions_roi.jsonl"], run + " ROI")
        classical, yolo = roi(classical_run), roi(yolo_run)
        check_predictions(classical, "K3", condition, selected)
        check_predictions(yolo, "yolo", condition, selected)
        # All three delivered stage indices can have identical bytes. The
        # index hash alone cannot identify a condition: verify every PNG too.
        candidates = sorted(
            index.matches("stage_index.csv", rs[classical_run + "/stages/stage_index.csv"]),
            key=lambda p: p.parent.parent.name != classical_run,
        )
        stage_path = stage_root = None
        for candidate in candidates:
            try:
                candidate_root = stage_binding(candidate, selected)
                for row in csv_rows(candidate):
                    actual = candidate_root / rel_member(row["path"])
                    key = classical_run + "/" + actual.relative_to(candidate.parent.parent).as_posix()
                    if key not in rs or digest(actual) != rs[key]:
                        raise ValueError("Stage PNG hash hatasi: " + str(actual))
            except (OSError, ValueError):
                continue
            stage_path, stage_root = candidate, candidate_root
            break
        if stage_path is None:
            raise ValueError("Eksik/dogrulanamayan stage index veya PNG: " + classical_run)
        profiles[profile_key(condition, "K3")] = dict(
            data_root=data_root, manifest_path=manifest_file, gt_path=gt,
            classical_path=classical, yolo_path=yolo, metadata_path=meta,
            summary_path=summary, stage_path=stage_path, stage_root=stage_root)
        print(condition, "K3: 50/50/50, GT 300, images + 15 stages OK")
    return {key: {field: portable_path(root, path) for field, path in fields.items()}
            for key, fields in profiles.items()}



def verify_visual_inputs(root, profiles, reader=None, draw=None):
    """Decode all unique test/ref/stage images using the actual UI reader.
    Also run an overlay smoke check per profile; no prediction or scoring.
    """
    from xml.etree import ElementTree
    if reader is None:
        from app.data_loader import load_image
        reader = load_image
    if draw is None:
        from app.visualization import draw_comparison
        draw = draw_comparison
    from app.presentation_data import BOX_CLASS_NAMES

    decoded = {}
    svg_checked = set()
    overlays = 0

    def checked(path, size):
        path = path.resolve()
        if path not in decoded:
            state = reader(path)
            decoded[path] = (tuple(state.shape), str(state.dtype))
            if decoded[path] != ((*size, 3), "uint8"):
                raise ValueError("UI goruntu boyut/kanal/tip hatasi: " + str(path))
            return state
        if decoded[path] != ((*size, 3), "uint8"):
            raise ValueError("Manifest goruntu boyut uyusmazligi: " + str(path))
        return None

    for name, fields in profiles.items():
        paths = {k: root / v for k, v in fields.items()}
        manifest = {r["sample_id"]: r for r in csv_rows(paths["manifest_path"]) if r["split"] == "test"}
        def size_of(row):
            return int(row["height"]), int(row["width"])
        for row in manifest.values():
            for field in ("reference_path", "test_path"):
                checked(paths["data_root"] / rel_member(row[field]), size_of(row))
        for row in csv_rows(paths["stage_path"]):
            checked(paths["stage_root"] / rel_member(row["path"]), size_of(manifest[row["sample_id"]]))
        if name == "real_clean":
            for filename in EVIDENCE:
                path = (paths["stage_root"] / filename).resolve()
                try:
                    svg = path.read_text(encoding="utf-8-sig")
                    tree = ElementTree.fromstring(svg[svg.index("<svg"):svg.rindex("</svg>") + 6])
                    if tree.tag.rsplit("}", 1)[-1] != "svg":
                        raise ValueError("SVG kok etiketi yok")
                except (ValueError, ElementTree.ParseError) as error:
                    raise ValueError("SVG hata kaniti okunamadi: " + str(path)) from error
                svg_checked.add(path)
        gt = records(jsonl_rows(paths["gt_path"]))
        classical = records(jsonl_rows(paths["classical_path"]))
        yolo = records(jsonl_rows(paths["yolo_path"]))
        # Include all registered clean evidence samples in the overlay checks.
        sample_ids = {next(iter(manifest))}
        if name == "real_clean":
            sample_ids.update(r["sample_id"] for r in csv_rows(paths["stage_path"]))
        for sample_id in sorted(sample_ids):
            row = manifest[sample_id]
            img = reader(paths["data_root"] / rel_member(row["test_path"]))
            for kind, predictions in (("classical", classical), ("yolo", yolo)):
                out = draw(img, predictions[sample_id]["boxes"], kind,
                           gt_boxes=gt[sample_id]["boxes"], class_names=BOX_CLASS_NAMES)
                if out.shape != img.shape or str(out.dtype) != "uint8":
                    raise ValueError("UI kutu cizim hatasi: " + name + "/" + sample_id)
                overlays += 1
        print("UI gorunum kontrolu:", name, "OK")

    print(f"GORSEL DOGRULAMA: {len(decoded)} benzersiz raster, {len(svg_checked)} SVG, {overlays} kutu cizimi OK")
    return len(decoded), len(svg_checked), overlays


def portable_path(root, path):
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def write_settings(path, old, profiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name("ui_settings.backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json")
        shutil.copy2(path, backup)
        print("Ayar yedegi:", backup)
    # Preserve legacy "real" and mock profiles, navigation and other settings.
    new = {**old, **profiles, "last_mode": "Gerçek sonuçlar", "last_condition": "clean", "last_classical": "K3"}
    fd, name = tempfile.mkstemp(prefix="ui_settings-", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(new, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", action="append", default=[], help="ZIP dosyasi veya ZIP'lerin bulundugu klasor (tekrarlanabilir)")
    parser.add_argument("--search-root", action="append", default=[], help="Onceden cikarilmis teslimlerin ek kok dizini (tekrarlanabilir)")
    parser.add_argument("--check-only", action="store_true", help="Ayar dosyasini yazma")
    parser.add_argument("--verify-images", action="store_true", help="Tum benzersiz gercek goruntuleri UI okuyucusuyla ac, SVG ve ornek kutu cizimini denetle")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    settings_file = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DefectVision/ui_settings.json"
    try:
        old = read_json(settings_file) if settings_file.is_file() else {}
        if not isinstance(old, dict):
            raise ValueError("UI ayar dosyasi JSON nesnesi degil")
        reports = report_records(root)
        hints = []
        for key, value in old.items():
            if key.startswith("real") and isinstance(value, dict):
                hints.extend(root / v for k, v in value.items() if isinstance(v, str) and v and k.endswith(("_path", "_root")))
        roots = [root / "artifacts", root / "data", *args.search_root]
        def build():
            return bind_profiles(root, reports, FileIndex(roots, hints))
        try:
            profiles = build()
        except (OSError, ValueError) as error:
            if not args.archives:
                raise
            print("Yerel dosyalar eksik:", error)
            unpack_deliveries(root, args.archives, reports)
            profiles = build()
        if args.verify_images:
            verify_visual_inputs(root, profiles)
        if not args.check_only:
            write_settings(settings_file, old, profiles)
            print("6 GERCEK UI PROFILI KURULDU:", settings_file)
        print("TUM GERCEK UI GIRDILERI DOGRULANDI. Yeni deney veya veri degisikligi yok.")
    except (OSError, ValueError, KeyError, TypeError, StopIteration, ImportError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Kurulum tamamlanamadi; ayarlar degistirilmedi.\n{error}\n")


if __name__ == "__main__":
    main()
