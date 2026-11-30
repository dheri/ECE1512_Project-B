"""Build the editable Project B report, its evidence bundle, and a code ZIP."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def stage_evidence(destination, restoration, codec, ablations, crop_size):
    for source, target, entries in [
        (restoration, "restoration", ("spatial_only/best.pt", "spatial_only/config.json",
         "spatial_only/history.json", "results")),
        (codec, "codec", ("best.pt", "config.json", "data_protocol.json", "history.csv",
         "warmup.json", "test_metrics.json", "resources.json", "jpeg_comparison")),
        (ablations, "ablations", ("summary.json", "per_image.csv", "rate_distortion.png",
         "decoded_examples.png", "pruned.pt", "context.pt")),
        (crop_size, "crop_size_256", ("summary.json", "per_image.csv", "rate_distortion.png")),
    ]:
        if not source:
            continue
        for name in entries:
            item, out = source / name, destination / target / name
            out.parent.mkdir(parents=True, exist_ok=True)
            if item.is_dir():
                shutil.copytree(item, out, dirs_exist_ok=True)
            else:
                shutil.copyfile(item, out)


def values(evidence):
    rest = rows(evidence / "restoration/results/metrics_long.csv")
    by_q = {(int(r["Q"]), r["Method"]): r for r in rest}
    assert len(rest) == 10 and len(by_q) == 10
    table = [["Q", "File BPP", "JPEG PSNR", "CNN PSNR", "JPEG SSIM", "CNN SSIM"]]
    for q in (10, 15, 20, 25, 30):
        y, x = by_q[q, "JPEG"], by_q[q, "CNN + L1"]
        assert x["BPP"] == y["BPP"] and x["Images"] == y["Images"] == "1576"
        table.append([str(q), f"{float(y['BPP']):.3f}",
                      *(f"{float(r[key]):.{dp}f}" for key, dp in (("PSNR", 2), ("SSIM", 4))
                        for r in (y, x))])
    data = json.loads((evidence / "ablations/summary.json").read_text())
    variants = {r["method"]: r for r in data["results"] if r["q"] == ""}
    base, pruned, context = (variants[k] for k in ("VQ 256 / zlib", "VQ 128 / zlib", "VQ 256 / context"))
    ref = json.loads((evidence / "codec/jpeg_comparison/summary.json").read_text())["metrics"][0]
    assert base["bpp"] == ref["actual_bpp"] and abs(base["psnr"] - ref["mean_psnr"]) < 0.001
    assert abs(base["ssim"] - ref["mean_ssim"]) < 0.0001 and data["exact_index_and_image_checks"] == 768
    codec = [["Codec", "File BPP", "Payload BPP", "PSNR (dB)", "SSIM", "Shared KiB"]]
    for row, key in zip((base, pruned, context), ("base", "pruned", "context")):
        codec.append([row["method"], f"{row['bpp']:.3f}", f"{row['payload_bpp']:.3f}",
                      f"{row['psnr']:.2f}", f"{row['ssim']:.4f}", f"{data['checkpoints'][key]/1024:.1f}"])
    curves = {}
    for method in ("jpeg", "jpeg_opt"):
        available = [r for r in data["results"] if r["method"] == method]
        curves[method] = min(available, key=lambda r: abs(r["bpp"] - base["bpp"]))
    j, jo = curves["jpeg"], curves["jpeg_opt"]
    comparison = (f"The baseline reaches {base['psnr']:.2f} dB and {base['ssim']:.4f} at {base['bpp']:.3f} BPP. "
                  f"The nearest standard JPEG point is Q{j['q']}: {j['bpp']:.3f} BPP, {j['psnr']:.2f} dB, "
                  f"SSIM {j['ssim']:.4f}. The nearest optimized-table point is Q{jo['q']}: {jo['bpp']:.3f} BPP, "
                  f"{jo['psnr']:.2f} dB, SSIM {jo['ssim']:.4f}. These are nearby operating points, not "
                  "identical rates. The learned checkpoint is assumed to be available at the receiver.")
    active = context["modes"]["1"] + context["modes"]["2"]
    sign_word = "lowered" if context["bpp"] < base["bpp"] else "increased"
    pruning_result = (f"lowered full-file rate by {base['bpp']-pruned['bpp']:.3f} BPP"
                      if pruned["bpp"] <= base["bpp"] else
                      f"increased full-file rate by {pruned['bpp']-base['bpp']:.3f} BPP")
    discussion = (f"**What the ablations show.** The retained codewords covered {data['coverage']:.1%} of "
                  f"calibration assignments. Pruning {pruning_result} and changed PSNR by "
                  f"{pruned['psnr']-base['psnr']:+.2f} dB. Fewer nominal bits per index did not guarantee "
                  "a smaller zlib stream after reassignment and repacking. The context-enabled container chose arithmetic "
                  f"coding for {active} of 256 crops and {sign_word} full-file rate by "
                  f"{abs(context['bpp']-base['bpp']):.3f} BPP at unchanged quality. Its shared checkpoint "
                  "is larger because the decoder also needs the fitted frequency tables.")
    return {"restoration": table, "codec": codec}, comparison, discussion


def larger_crop_comparison(evidence):
    data = json.loads((evidence / "crop_size_256/summary.json").read_text())
    zlib, context = (next(r for r in data["results"] if r["method"] == name)
                     for name in ("VQ 256 / zlib", "VQ 256 / context"))
    assert data["crop_size"] == 256 and data["training_crop_size"] == 64
    assert data["test_count"] == zlib["n"] == context["n"] == 256
    assert data["exact_index_and_image_checks"] == 512
    assert all(zlib[key] == context[key] for key in ("psnr", "ssim"))
    matches = [data["matched_jpeg"][r["method"]]["interpolated"] for r in (zlib, context)]
    psnr = [zlib["psnr"] - m["psnr"] for m in matches]
    ssim = [zlib["ssim"] - m["ssim"] for m in matches]
    return (
        "**Larger crops.** Without retraining, both codecs encoded 256×256 center crops from "
        "the same 256 test images. Zlib and context coding used "
        f"{zlib['bpp']:.3f} and {context['bpp']:.3f} whole-file BPP, excluding the checkpoints, "
        f"with identical decoded pixels ({zlib['psnr']:.2f} dB, {zlib['ssim']:.4f} SSIM). "
        f"All {data['exact_index_and_image_checks']} files decoded to the exact indices and images. "
        "At equal mean BPP, estimated gains over optimized JPEG were "
        f"{psnr[0]:.2f} and {psnr[1]:.2f} dB and {ssim[0]:.4f} and {ssim[1]:.4f} SSIM, "
        "respectively, using linear interpolation between adjacent JPEG points."
    )


LATEX_TOKENS = re.compile(
    r"(\$[^$]+\$|\*\*[^*]+\*\*|https?://\S+|\[\d+(?:, [^\]]+)?\]"
    r"|\bFig\. [1-3]\b|\bTable (?:II|I)\b)"
)
LATEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "×": r"\ensuremath{\times}",
    "–": "--", "−": r"\ensuremath{-}", "λ": r"\ensuremath{\lambda}",
    "“": "``", "”": "''", "’": "'", "é": r"\'{e}", "á": r"\'{a}",
})
LINK_LABELS = {
    "doi.org": "DOI", "arxiv.org": "arXiv", "openaccess.thecvf.com": "CVF",
    "huggingface.co": "Dataset page",
}


def latex_text(line):
    parts = []
    for i, part in enumerate(LATEX_TOKENS.split(line)):
        if i % 2 == 0:
            parts.append(part.translate(LATEX_ESCAPES))
        elif part.startswith("$"):
            parts.append(part)
        elif part.startswith("**"):
            parts.append(r"\textbf{" + latex_text(part[2:-2]) + "}")
        elif part.startswith("http"):
            host = part.split("/")[2]
            label = LINK_LABELS.get(host)
            parts.append(rf"\href{{{part}}}{{{label}}}" if label else rf"\url{{{part}}}")
        elif part.startswith("Fig. "):
            parts.append(rf"Fig.~\ref{{fig:{part[-1]}}}")
        elif part.startswith("Table "):
            key = "codec" if part.endswith("II") else "restoration"
            parts.append(rf"Table~\ref{{tab:{key}}}")
        else:
            number, _, note = part[1:-1].partition(", ")
            optional = f"[{latex_text(note)}]" if note else ""
            parts.append(rf"\cite{optional}{{ref:{number}}}")
    return "".join(parts)


def latex_table(key, caption, rows):
    cols = "l" + "r" * (len(rows[0]) - 1)
    env = "table" if key == "restoration" else "table*"
    header = [rf"\textbf{{{latex_text(item)}}}" for item in rows[0]]
    if env == "table":
        header = [r"\shortstack[r]{" + r"\\".join(item.split(" ")) + "}" for item in rows[0]]
    lines = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{latex_text(caption)}}}",
             rf"\label{{tab:{key}}}", r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{cols}}}",
             r"\hline", " & ".join(header) + r" \\", r"\hline"]
    lines.extend(" & ".join(map(latex_text, row)) + r" \\" for row in rows[1:])
    return "\n".join([*lines, r"\hline", r"\end{tabular}", rf"\end{{{env}}}"])


def latex_body(lines, tables):
    blocks = []
    iterator = iter(lines)
    for line in iterator:
        if line == "## References":
            blocks.append(r"\begin{thebibliography}{9}")
            for entry in iterator:
                number, reference = re.fullmatch(r"\[(\d+)\] (.+)", entry).groups()
                blocks.append(rf"\bibitem{{ref:{number}}} {latex_text(reference)}")
            blocks.append(r"\end{thebibliography}")
        elif line.startswith("## "):
            heading = re.sub(r"^[IVX]+\. ", "", line[3:])
            blocks.append(rf"\section{{{latex_text(heading)}}}")
        elif line.startswith("### "):
            heading = re.sub(r"^[A-Z]\. ", "", line[4:])
            blocks.append(rf"\subsection{{{latex_text(heading)}}}")
        elif m := re.fullmatch(r"Table [IVX]+\. (.+)", line):
            key = re.fullmatch(r"\{\{table:(\w+)\}\}", next(iterator)).group(1)
            blocks.append(latex_table(key, m[1], tables[key]))
        elif m := re.fullmatch(r"!\[Fig\. (\d+)\. (.+)\]\(([^)]+)\)", line):
            number, caption, path = m.groups()
            env = "figure" if number == "1" else "figure*"
            width = {"1": r"\columnwidth", "2": r"\textwidth", "3": r".9\textwidth"}[number]
            blocks.append("\n".join([
                rf"\begin{{{env}}}[!t]", r"\centering",
                rf"\includegraphics[width={width}]{{{path}}}",
                rf"\caption{{{latex_text(caption)}}}", rf"\label{{fig:{number}}}",
                rf"\end{{{env}}}",
            ]))
        elif line.startswith("$$") and line.endswith("$$"):
            blocks.append("\n".join([r"\begin{equation}", line[2:-2], r"\end{equation}"]))
        else:
            blocks.append(latex_text(line))
    return "\n\n".join(blocks)


def latex_document(source, tables):
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    title, byline, repository, abstract, *body = lines
    author, affiliation, course = byline.split(" · ")
    fields = dict(TITLE=latex_text(title.removeprefix("# ")), AUTHOR=latex_text(author),
                  AFFILIATION=latex_text(affiliation), COURSE=latex_text(course),
                  REPOSITORY=latex_text(repository.removeprefix("Project repository: ")),
                  ABSTRACT=latex_text(abstract.removeprefix("**Abstract.** ")),
                  BODY=latex_body(body, tables))
    template = (PROJECT / "report/ieee_template.tex").read_text()
    return re.sub(r"@@(\w+)@@", lambda m: fields[m[1]], template)


def render(args, evidence):
    tables, comparison, discussion = values(evidence)
    source = (PROJECT / "report/report.md").read_text()
    if args.repo_url:
        source = re.sub(r"^Project repository: .*$", lambda _: "Project repository: " + args.repo_url,
                        source, count=1, flags=re.M)
    source = (source.replace("{{comparison}}", comparison)
              .replace("{{larger_crop_comparison}}", larger_crop_comparison(evidence))
              .replace("{{ablation_discussion}}", discussion))

    args.work.mkdir(parents=True, exist_ok=True)
    pdf = args.output / "ECE1512_ProjectB_Report.pdf"
    with TemporaryDirectory(dir=args.work) as work:
        build = Path(work)
        (build / "evidence").symlink_to(evidence.resolve(), target_is_directory=True)
        tex = build / pdf.with_suffix(".tex").name
        tex.write_text(latex_document(source, tables))
        result = subprocess.run([str(args.tectonic), "--keep-logs", "--outdir", str(build), str(tex)],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        log = tex.with_suffix(".log").read_text(errors="replace")
        issues = re.findall(r"^.*(?:Missing character:|There were undefined (?:references|citations)|Overfull \\hbox).*$",
                            log, re.M)
        if issues:
            raise RuntimeError("\n".join(issues))
        shutil.copyfile(build / pdf.name, pdf)
    with pdf.open("rb") as handle:
        assert handle.read(5) == b"%PDF-"
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
    assert 0 < pages <= 20, info
    print(f"Verified {pages}-page IEEE conference PDF: {pdf}")

    for key, table in tables.items():
        lines = ["| " + " | ".join(row) + " |" for row in table]
        lines.insert(1, "| " + " | ".join(["---"] * len(table[0])) + " |")
        source = source.replace(f"{{{{table:{key}}}}}", "\n".join(lines))
    source = re.sub(r"^(!\[.*?\]\()(restoration|ablations)/", r"\g<1>evidence/\2/", source, flags=re.M)
    (args.output / "ECE1512_ProjectB_Editable.md").write_text(source)


def package(args, evidence):
    dest = args.output / "ECE1512_ProjectB_Code.zip"
    output = args.output.resolve()
    nested_output = PROJECT in output.parents
    editable = "ECE1512_ProjectB_Editable.md"
    pdf = "ECE1512_ProjectB_Report.pdf"
    notebooks = {"JPEG_Restoration_Rerun_Safe.ipynb", "DNN_Compression_Student.ipynb"}
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(PROJECT.rglob("*")):
            rel = path.relative_to(PROJECT)
            if rel == Path(editable) or (nested_output and path.is_relative_to(output)):
                continue
            if any(part.startswith(".") or part in ("runs", "data_1um_bicubic", "__pycache__", "evidence",
                                                    "tmp", "outputs", "rebuilt")
                   for part in rel.parts):
                continue
            if not path.is_file() or not (path.suffix in (".py", ".md", ".tex", ".txt") or path.name in notebooks):
                continue
            if path.name in notebooks:
                notebook = json.loads(path.read_text())
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell["outputs"], cell["execution_count"] = [], None
                    cell.get("metadata", {}).pop("execution", None)
                notebook.get("metadata", {}).pop("widgets", None)
                archive.writestr(str(rel), json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
            else:
                archive.write(path, rel)
        for path in sorted(evidence.rglob("*")):
            if path.is_file():
                archive.write(path, Path("evidence") / path.relative_to(evidence))
        archive.write(args.output / editable, editable)
        archive.write(args.output / pdf, Path("report") / pdf)
    with ZipFile(dest) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)), "Duplicate paths in the code ZIP"
        assert archive.testzip() is None
        assert {editable, f"report/{pdf}", "report/report.md", "report/ieee_template.tex",
                "evidence/codec/best.pt", "evidence/ablations/per_image.csv",
                "evidence/restoration/results/metrics_long.csv", "evidence/crop_size_256/summary.json",
                "evidence/crop_size_256/per_image.csv", "evidence/crop_size_256/rate_distortion.png"} <= set(names)
        print(f"Verified complete code ZIP ({len(names)} files): {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tectonic", default="tectonic", help="Tectonic executable (default: on PATH)")
    p.add_argument("--work", type=Path, default=ROOT/"tmp")
    p.add_argument("--output", type=Path, default=ROOT/"outputs")
    p.add_argument("--repo-url", default="")
    p.add_argument("--restoration-run", type=Path)
    p.add_argument("--codec-run", type=Path)
    p.add_argument("--ablations-run", type=Path)
    p.add_argument("--crop-size-run", type=Path, help="Override the larger-crop evidence when staging runs")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = (args.restoration_run, args.codec_run, args.ablations_run)
    if any(sources) and not all(sources):
        p.error("when collecting evidence, pass all three source directories")
    if args.crop_size_run and not all(sources):
        p.error("--crop-size-run is only used when staging all three original runs")
    evidence = args.output / "evidence" if all(sources) else PROJECT / "evidence"
    if all(sources):
        stage_evidence(evidence, *sources, args.crop_size_run or PROJECT / "evidence/crop_size_256")
    render(args, evidence)
    package(args, evidence)


if __name__ == "__main__":
    main()
