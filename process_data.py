import os
import pandas as pd
import sentencepiece as spm
import string
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from soe_vinorm import SoeNormalizer

# ----------------------------
# Worker initialization
# ----------------------------
sp = None
normalizer = None
translator = None

def init_worker(spm_model):
    global sp, normalizer, translator
    sp = spm.SentencePieceProcessor(model_file=spm_model)
    normalizer = SoeNormalizer()
    translator = str.maketrans('', '', string.punctuation)

# ----------------------------
# Process a batch of sentences
# ----------------------------
def process_batch(batch):
    results = []
    for sent in batch:
        sent = sent.strip()

        # Skip if UNK
        tokens = sp.encode(sent, out_type=int)
        if any(t == sp.unk_id() for t in tokens):
            continue

        sent = sent.lower()
        sent = sent.translate(translator)
        sent = normalizer.normalize(sent)
        results.append(sent)
    return results

# ----------------------------
# Chunk function
# ----------------------------
def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

# ----------------------------
# MAIN: process list of parquet files
# ----------------------------
if __name__ == "__main__":
    parquet_files = [
        r"D:\Project\Data\vietnamese-corpus\data\train-00000-of-00025.parquet",
        r"D:\Project\Data\vietnamese-corpus\data\train-00001-of-00025.parquet",
        r"D:\Project\Data\vietnamese-corpus\data\train-00002-of-00025.parquet",
        # thêm bao nhiêu file tùy bạn
    ]

    spm_model = r"D:\Project\Data\sentencepiece.bpe.model"
    output = "output.txt"

    num_workers = os.cpu_count()
    chunk_size = 50000  # 20k–100k tùy RAM

    with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=init_worker,
            initargs=(spm_model,)
        ) as exe:

        with open(output, "w", encoding="utf-8") as fout:

            # Loop qua từng parquet file
            for pq in parquet_files:
                print(f"Đang xử lý: {pq}")
                df = pd.read_parquet(pq)
                texts = df["text"].astype(str).tolist()

                batches = list(chunk_list(texts, chunk_size))

                # tqdm theo batch của từng file
                for batch_result in tqdm(
                        exe.map(process_batch, batches),
                        total=len(batches),
                        desc=f"Processing {os.path.basename(pq)}"
                    ):
                    # ghi theo batch
                    for line in batch_result:
                        fout.write(line + "\n")

    print("DONE.")
