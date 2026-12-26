from pathlib import Path
from pypdf import PdfReader

keywords = (
    "counsel",
    "synchrony",
    "social-media",
    "emotional-relationships",
    "harm-reduction",
    "prevention",
)
pdf_dir = Path("tmp_sciencedirect/pdfs")
out = Path("tmp_sciencedirect/extracted/mizu_relevant_papers.md")

chunks = []
for pdf in sorted(pdf_dir.rglob("*.pdf")):
    name_l = pdf.name.lower()
    if not any(k in name_l for k in keywords):
        continue
    reader = PdfReader(str(pdf))
    text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages)
    chunks.append(f"# {pdf.name}\n\n{text[:15000]}\n")

out.write_text("\n---\n\n".join(chunks), encoding="utf-8", errors="replace")
print(f"Bundled {len(chunks)} PDFs -> {out} ({out.stat().st_size} bytes)")
