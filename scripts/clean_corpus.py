import os
import re

# Directory with your raw Wikipedia-style corpus
INPUT_DIR = r"D:\ISR_Project\data\wikipedia\raw"
OUTPUT_FILE = r"D:\ISR_Project\data\wikipedia\cleaned_corpus.txt"

def clean_text(text):
    # Basic cleaning
    text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
    text = re.sub(r'[^\x00-\x7F]+', '', text)  # Remove non-ASCII chars
    return text.strip()

def collect_clean_paragraphs(input_dir):
    paragraphs = []
    for filename in os.listdir(input_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(input_dir, filename), 'r', encoding='utf-8') as file:
                raw = file.read()
                splits = raw.split('\n\n')  # split paragraphs
                for para in splits:
                    cleaned = clean_text(para)
                    if len(cleaned) > 100:  # keep only meaningful chunks
                        paragraphs.append(cleaned)
    return paragraphs

def save_cleaned(paragraphs, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        for para in paragraphs:
            f.write(para + '\n\n')

if __name__ == "__main__":
    paras = collect_clean_paragraphs(INPUT_DIR)
    save_cleaned(paras, OUTPUT_FILE)
    print(f"[✓] Saved {len(paras)} cleaned paragraphs to {OUTPUT_FILE}")
