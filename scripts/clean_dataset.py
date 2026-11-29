import json
from pathlib import Path


# --------------------------------------------------
# 1. Find the project folder
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data"

TRAIN_FILE = DATA_DIR / "test_raw.jsonl"

SYSTEM_PROMPT_FILE = DATA_DIR / "system_prompt.txt"

OUTPUT_FILE = DATA_DIR / "test_finetuning.jsonl"


# --------------------------------------------------
# 2. Read the system prompt
# --------------------------------------------------

with open(SYSTEM_PROMPT_FILE, "r", encoding="utf-8") as file:
    system_prompt = file.read().strip()


# --------------------------------------------------
# 3. Read the raw training dataset
# --------------------------------------------------

training_data = []

with open(TRAIN_FILE, "r", encoding="utf-8") as file:

    for line in file:

        # Convert each JSON line into a Python dictionary
        record = json.loads(line)

        training_data.append(record)


print(f"Loaded {len(training_data)} training records.")


# --------------------------------------------------
# 4. Convert raw data into fine-tuning format
# --------------------------------------------------

finetuning_data = []

for record in training_data:

    # The customer's original message
    customer_message = record["message"]

    # The correct labels converted into JSON text
    expected_output = {
        "category": record["category"],
        "urgency": record["urgency"],
        "needs_human": record["needs_human"]
    }

    # Create one training example
    example = {
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": customer_message
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    expected_output,
                    ensure_ascii=False
                )
            }
        ]
    }

    finetuning_data.append(example)


# --------------------------------------------------
# 5. Save the converted dataset
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for example in finetuning_data:

        json_line = json.dumps(
            example,
            ensure_ascii=False
        )

        file.write(json_line + "\n")


# --------------------------------------------------
# 6. Print the result
# --------------------------------------------------

print("Fine-tuning dataset created successfully!")

print(f"Output file: {OUTPUT_FILE}")

print(f"Total examples: {len(finetuning_data)}")


# --------------------------------------------------
# 7. Preview the first example
# --------------------------------------------------

print("\nPreview of the first fine-tuning example:\n")

print(
    json.dumps(
        finetuning_data[0],
        indent=2,
        ensure_ascii=False
    )
)