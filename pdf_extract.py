import sys
from pathlib import Path
from pdfminer.high_level import extract_text


def extract_pdf_text(pdf_path: str) -> str:
	path = Path(pdf_path)
	if not path.exists():
		raise FileNotFoundError(f"PDF not found: {pdf_path}")
	text = extract_text(str(path))
	return text


def save_text(text: str, out_path: str) -> None:
	Path(out_path).write_text(text, encoding="utf-8")


def main() -> None:
	if len(sys.argv) < 2:
		print("Usage: python pdf_extract.py <pdf_path> [out_txt]")
		sys.exit(1)
	pdf_path = sys.argv[1]
	out_path = sys.argv[2] if len(sys.argv) > 2 else str(Path(pdf_path).with_suffix(".txt"))
	text = extract_pdf_text(pdf_path)
	save_text(text, out_path)
	print(f"Saved extracted text to: {out_path}")


if __name__ == "__main__":
	main()
