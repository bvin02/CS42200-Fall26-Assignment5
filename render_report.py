"""Create the Markdown source and single Brightspace PDF from real results."""

from __future__ import annotations

import argparse
import csv
import html
import inspect
import re
import statistics
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

import analyze
import benchmark
import collectives


REPO = "https://github.com/bvin02/CS42200-Fall26-Assignment5"


def source_link(module, function) -> str:
    lines, start = inspect.getsourcelines(function)
    filename = Path(inspect.getfile(function)).name
    return f"{REPO}/blob/main/{filename}#L{start}-L{start + len(lines) - 1}"


def report_markdown(metadata: dict, rows: list[dict], output_dir: Path) -> str:
    lookup = {(r["operation"], r["algorithm"], r["ranks"], r["message_bytes"]): r
              for r in rows}

    def ms(operation: str, algorithm: str, p: int, size: int) -> str:
        return f"{lookup[operation, algorithm, p, size]['median_ms']:.3f}"

    sizes = metadata["message_sizes"]
    p = metadata["fixed_ranks"]
    fixed = metadata["fixed_message_bytes"]
    names = {1024: "1 KiB", 16384: "16 KiB", 262144: "256 KiB",
             1048576: "1 MiB", 8388608: "8 MiB"}
    ag_size_table = "\n".join(
        f"| {names.get(size, str(size) + ' B')} | {ms('allgather', 'ring', p, size)} | "
        f"{ms('allgather', 'recursive_doubling', p, size)} | {ms('allgather', 'swing', p, size)} |"
        for size in sizes)
    bc_size_table = "\n".join(
        f"| {names.get(size, str(size) + ' B')} | {ms('broadcast', 'binary_tree', p, size)} | "
        f"{ms('broadcast', 'binomial_tree', p, size)} |"
        for size in sizes)
    ag_rank_table = "\n".join(
        f"| {ranks} | {ms('allgather', 'ring', ranks, fixed)} | "
        f"{ms('allgather', 'recursive_doubling', ranks, fixed)} | "
        f"{ms('allgather', 'swing', ranks, fixed)} |"
        for ranks in metadata["ranks"])
    bc_rank_table = "\n".join(
        f"| {ranks} | {ms('broadcast', 'binary_tree', ranks, fixed)} | "
        f"{ms('broadcast', 'binomial_tree', ranks, fixed)} |"
        for ranks in metadata["ranks"])
    ring_large = lookup["allgather", "ring", p, sizes[-1]]["median_ms"]
    swing_large = lookup["allgather", "swing", p, sizes[-1]]["median_ms"]
    binary_large = lookup["broadcast", "binary_tree", p, sizes[-1]]["median_ms"]
    binomial_large = lookup["broadcast", "binomial_tree", p, sizes[-1]]["median_ms"]
    diagnostic_note = ""
    diagnostic_path = output_dir / "diagnostics" / "p4_repeat_raw_timings.csv"
    if diagnostic_path.is_file():
        with diagnostic_path.open(newline="") as stream:
            diagnostic = list(csv.DictReader(stream))
        repeat = [float(row["completion_seconds"]) * 1000 for row in diagnostic
                  if row["operation"] == "allgather" and row["algorithm"] == "swing"
                  and int(row["ranks"]) == 4 and int(row["message_bytes"]) == 1048576]
        if len(repeat) != 10 or len(diagnostic) != 50:
            raise ValueError("Incomplete 4-rank diagnostic dataset")
        original = lookup["allgather", "swing", 4, 1048576]
        diagnostic_note = (
            "The saved 4-rank Swing result at 1 MiB is nonmonotonic: "
            f"median {original['median_ms']:.3f} ms, range "
            f"{original['min_ms']:.3f}-{original['max_ms']:.3f} ms, compared with "
            "the saved 8-rank median of "
            f"{lookup['allgather', 'swing', 8, 1048576]['median_ms']:.3f} ms. "
            "A separate live 10-trial rerun at 4 ranks measured median "
            f"{statistics.median(repeat):.3f} ms, range "
            f"{min(repeat):.3f}-{max(repeat):.3f} ms. "
            "This indicates run-to-run variation; it does not establish that "
            "4 ranks are inherently slower than 8. The rerun is saved under "
            "`results/diagnostics/` and is excluded from the original "
            "175-sample plots and tables."
        )
    source_links = (
        f"[ring AllGather]({source_link(collectives, collectives.allgather_ring)}), "
        f"[recursive doubling]({source_link(collectives, collectives.allgather_recursive_doubling)}), "
        f"[Swing peer and exchange]({source_link(collectives, collectives.swing_peer)}), "
        f"[Swing AllGather]({source_link(collectives, collectives.allgather_swing)}), "
        f"[binary tree]({source_link(collectives, collectives.broadcast_binary_tree)}), "
        f"[binomial tree]({source_link(collectives, collectives.broadcast_binomial_tree)}), "
        f"[benchmark worker]({source_link(benchmark, benchmark._worker)}), and "
        f"[analysis and plots]({source_link(analyze, analyze.plot_summary)})."
    )
    return f"""# Assignment 5: Collective Communication

Bhavin Gupta | CS 422: Computer Networks | Fall 2026

Repository: [{REPO}]({REPO})

## 1. Implemented algorithms

All five requested algorithms use PyTorch's Gloo backend with point-to-point `isend`, `irecv`, and request `wait`. No built-in AllGather or Broadcast call implements the algorithms. Rank 0 is the Broadcast root. The AllGather output is in rank order.

- Ring AllGather: for p-1 rounds, each rank sends the newest block clockwise and receives one block from its counterclockwise neighbor. It sends one block of M/p bytes per round.
- Recursive doubling AllGather (distance halving): in log2(p) stages, rank r exchanges its accumulated blocks with r XOR (p/2), then r XOR (p/4), down to r XOR 1. The block count doubles each stage.
- Swing AllGather: the reverse-order Swing partner is `peer(r,s) = r + rho(k)` for even r, `r - rho(k)` for odd r (mod p), where `k = log2(p)-1-s` and `rho(k) = sum(i=0..k) (-2)^i`. Each pair exchanges its currently known block subset. For 8 ranks the partner distances are 3, 1, 1. The schedule is validated as a disjoint matching at every stage.
- Binary tree Broadcast: rank r receives from parent floor((r-1)/2), then forwards to children 2r+1 and 2r+2, if present.
- Binomial tree Broadcast: at stage s, each rank r < 2^s sends to r+2^s when that rank exists; the newly informed ranks receive from r-2^s.

The two doubling algorithms require power-of-two rank counts. This experiment uses p = 2, 4, and 8. The Swing peer rule follows the course's collective-communication lecture and [De Sensi et al., NSDI 2024]({"https://www.usenix.org/conference/nsdi24/presentation/de-sensi"}).

## 2. Measurement and correctness

This run used one Apple M2 MacBook Air with 8 logical CPUs, macOS, PyTorch {metadata['torch']}, and Gloo over `127.0.0.1`. There was no physical ring network. The measured rank counts were {', '.join(map(str, metadata['ranks']))}; the message sizes were {', '.join(names.get(size, str(size) + ' B') for size in sizes)}. For AllGather, M means total output size, with each rank contributing M/p bytes; for Broadcast, M is the root payload. The rank sweep holds M at {fixed // (1024 * 1024)} MiB.

For each of {len(rows)} configurations, there were {metadata['warmups']} warmups and {metadata['repetitions']} measured repetitions, in a shuffled but seeded order (seed {metadata['seed']}). Every rank checked complete tensor equality after every warmup and measured call. A barrier precedes the timing window. Completion time is latest finish minus earliest start across ranks, using the same host's monotonic clock. The barrier and two small timing reductions are outside the window. The raw file has {metadata['samples']} successful measured samples, and the plots show medians with interquartile-range bars. These are real local TCP transfers through Gloo; no timing values were simulated.

## 3. AllGather results

Median completion time at {p} ranks (milliseconds):

| Total M | Ring | Recursive doubling | Swing |
|---|---:|---:|---:|
{ag_size_table}

![AllGather by message size](plots/allgather_vs_size.png)

At fixed {fixed // (1024 * 1024)} MiB total output, median completion time was:

| Ranks | Ring | Recursive doubling | Swing |
|---:|---:|---:|---:|
{ag_rank_table}

![AllGather by rank count](plots/allgather_vs_ranks.png)

At 1 KiB and 8 ranks, recursive doubling and Swing finish in fewer stages than ring. At 8 MiB, ring's median was {ring_large:.3f} ms versus Swing's {swing_large:.3f} ms. The doubling implementations pack and unpack growing noncontiguous block sets, whereas ring sends tensor views of one block. On this single-host Gloo setup, that extra copying can outweigh the lower stage count. It is not a measurement of Swing on the torus networks it was designed for.

{diagnostic_note}

## 4. Broadcast results

Median completion time at {p} ranks (milliseconds):

| Payload M | Binary tree | Binomial tree |
|---|---:|---:|
{bc_size_table}

![Broadcast by message size](plots/broadcast_vs_size.png)

At fixed {fixed // (1024 * 1024)} MiB payload, median completion time was:

| Ranks | Binary tree | Binomial tree |
|---:|---:|
{bc_rank_table}

![Broadcast by rank count](plots/broadcast_vs_ranks.png)

At 8 MiB and 8 ranks, binomial tree took {binomial_large:.3f} ms versus {binary_large:.3f} ms for the heap-indexed binary tree. The two trees differ in sender participation by stage; their smaller-message medians are close enough that scheduling noise should be considered. These are local process timings, not network-wide performance estimates.

## 5. Verification, limitations, and reproduction

The unit tests check Swing and recursive-doubling peer matchings, doubling without overlap, and live Gloo correctness for all five algorithms at 2, 4, and 8 ranks. Every saved benchmark call also checks full output bytes on every process. `analyze.py` rejects missing, duplicate, invalid, or unexpected timing rows before plotting. Larger repeated sweeps were attempted, but this macOS Gloo build aborted with `Unexpected opcode` transport errors at 16 MiB and in 32/64 MiB probes. The saved 1 KiB to 8 MiB sweep completed; only those successful calls appear in the report. No switch, Ethernet ring, routing-table configuration, or in-person bonus demonstration was performed.

Reproduce from the repository root:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python benchmark.py --output results
.venv/bin/python analyze.py --output results
.venv/bin/python render_report.py --output results
.venv/bin/python audit_results.py
```

Code links: {source_links}

Saved evidence: `results/raw_timings.csv`, `results/summary.csv`, `results/metadata.json`, four plots in `results/plots/`, and the separate diagnostic under `results/diagnostics/`. Run timestamp: {metadata['started_utc']} to {metadata['finished_utc']}.

AI assistance was used to draft and check the code and report. I reviewed the implementations and am responsible for explaining them.
"""


def register_fonts() -> None:
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in (("DejaVu", "DejaVuSans.ttf"),
                           ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                           ("DejaVu-Mono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")


def inline(text: str) -> str:
    parts = re.split(r"(\[[^]]+\]\(https?://[^)]+\)|`[^`]+`)", text)
    out = []
    for part in parts:
        match = re.fullmatch(r"\[([^]]+)\]\((https?://[^)]+)\)", part)
        if match:
            out.append(f'<link href="{html.escape(match.group(2), quote=True)}" color="#175f9a">'
                       f'{html.escape(match.group(1))}</link>')
        elif part.startswith("`") and part.endswith("`"):
            out.append(f'<font name="DejaVu-Mono">{html.escape(part[1:-1])}</font>')
        else:
            out.append(html.escape(part))
    return "".join(out)


def styles() -> dict:
    base = getSampleStyleSheet()["Normal"]
    normal = ParagraphStyle("NormalText", parent=base, fontName="DejaVu",
                            fontSize=8.7, leading=12.7, spaceAfter=6.5)
    return {
        "title": ParagraphStyle("TitleText", parent=normal, fontName="DejaVu-Bold",
                                fontSize=17, leading=21, spaceAfter=10,
                                textColor=colors.HexColor("#17324f")),
        "h2": ParagraphStyle("HeadingText", parent=normal, fontName="DejaVu-Bold",
                             fontSize=11, leading=15, spaceBefore=10, spaceAfter=5,
                             keepWithNext=True, textColor=colors.HexColor("#17324f")),
        "normal": normal,
        "bullet": ParagraphStyle("BulletText", parent=normal, leftIndent=15,
                                 firstLineIndent=-9, spaceAfter=4),
        "code": ParagraphStyle("CodeText", parent=normal, fontName="DejaVu-Mono",
                               fontSize=6.4, leading=9, leftIndent=8,
                               spaceBefore=3, spaceAfter=8,
                               backColor=colors.HexColor("#f0f4f7")),
        "cell": ParagraphStyle("CellText", parent=normal, fontSize=7.5,
                               leading=10, spaceAfter=0),
        "cell_header": ParagraphStyle("CellHead", parent=normal,
                                      fontName="DejaVu-Bold", fontSize=7.4,
                                      leading=10, spaceAfter=0),
    }


def markdown_story(text: str, source: Path):
    st = styles()
    story = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "```":
            code = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                code.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(code), st["code"],
                                      maxLineLength=120, splitChars=" "))
            i += 1
            continue
        if line.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", c) for c in cells):
                    rows.append(cells)
                i += 1
            columns = len(rows[0])
            content = [[Paragraph(inline(cell), st["cell_header"] if row_number == 0 else st["cell"])
                        for cell in row] for row_number, row in enumerate(rows)]
            table = Table(content, colWidths=[6.95 * inch / columns] * columns,
                          repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4ecf3")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f6f8fa")]),
                ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#c7d3dd")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.extend([table, Spacer(1, 7)])
            continue
        if line.startswith("!["):
            match = re.fullmatch(r"!\[([^]]+)\]\(([^)]+)\)", line)
            if not match:
                raise ValueError(f"Invalid image Markdown: {line}")
            story.append(Image(str(source.parent / match.group(2)),
                               width=6.88 * inch, height=3.44 * inch, hAlign="CENTER"))
            story.append(Spacer(1, 5))
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), st["title"]))
            story.append(HRFlowable(width="100%", thickness=1,
                                    color=colors.HexColor("#b9c8d5")))
            story.append(Spacer(1, 8))
            i += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), st["h2"]))
            i += 1
            continue
        if line.startswith("- "):
            story.append(Paragraph("&#8226; " + inline(line[2:]), st["bullet"]))
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "- ", "|", "```", "![")):
            paragraph.append(lines[i].strip())
            i += 1
        story.append(Paragraph(inline(" ".join(paragraph)), st["normal"]))
    return story


def page_footer(canvas, doc) -> None:
    canvas.saveState()
    width, _ = letter
    canvas.setStrokeColor(colors.HexColor("#d8e1e8"))
    canvas.line(.63 * inch, .52 * inch, width - .63 * inch, .52 * inch)
    canvas.setFont("DejaVu", 7.5)
    canvas.setFillColor(colors.HexColor("#566575"))
    canvas.drawString(.65 * inch, .35 * inch, "CS 422  |  Assignment 5  |  Bhavin Gupta")
    canvas.drawRightString(width - .65 * inch, .35 * inch, str(doc.page))
    canvas.restoreState()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    metadata, summary = analyze.summarize(args.output)
    analyze.plot_summary(args.output, metadata, summary)
    source = args.output / "report.md"
    output = args.output / "report.pdf"
    source.write_text(report_markdown(metadata, summary, args.output))
    register_fonts()
    doc = SimpleDocTemplate(str(output), pagesize=letter, leftMargin=.65 * inch,
                            rightMargin=.65 * inch, topMargin=.62 * inch,
                            bottomMargin=.68 * inch,
                            title="Assignment 5 - Collective Communication",
                            author="Bhavin Gupta")
    doc.build(markdown_story(source.read_text(), source),
              onFirstPage=page_footer, onLaterPages=page_footer)
    print(output)


if __name__ == "__main__":
    main()
