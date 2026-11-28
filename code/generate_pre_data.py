import json

def convert_to_rank_list_sst5(input_path: str, output_path: str):
    label_list = ["very negative", "negative", "neutral", "positive", "very positive"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["text"]
            label_id = item["label"]  # 0 ~ 4

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the sentence is {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"sentence: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_AGNews(input_path: str, output_path: str):
    label_list = ["World", "Sports", "Business", "Science/Technology"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["text"]
            label_id = item["label"]  # 0 ~ 3

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the news topic is {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"news: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_Emotion(input_path: str, output_path: str):
    label_list = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["text"]
            label_id = item["label"]  # 0 ~ 5

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the emotion in the text is {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"text: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_sst2(input_path: str, output_path: str):
    label_list = ["negative", "positive"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["func"]
            label_id = item["target"]  # 0 ~ 1

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the sentence is {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"sentence: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_Devign(input_path: str, output_path: str):
    label_list = ["non-vulnerable", "vulnerable"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["func"]
            label_id = item["target"]  # 0 ~ 1

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the code is {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"code: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_CoLA(input_path: str, output_path: str):
    label_list = ["unacceptable", "acceptable"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text = item["text"]
            label_id = item["label"]  # 0 ~ 1

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the sentence is grammatically {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text": f"sentence: {text}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_BCB(input_path: str, output_path: str):
    label_list = ["not semantically similar", "semantically similar"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            code1 = item["code1"]
            code2 = item["code2"]
            label_id = item["label"]  # 0 ~ 1

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the two code snippets are {label}"
                for label in sorted_labels
            ]

            output_item = {
                "code1": f"code: {code1}",
                "code2": f"code: {code2}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


def convert_to_rank_list_MRPC(input_path: str, output_path: str):
    label_list = ["not semantically equivalent", "semantically equivalent"]
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            item = json.loads(line)
            text1 = item["text1"]
            text2 = item["text2"]
            label_id = item["label"]  # 0 ~ 1

            sorted_labels = sorted(
                label_list,
                key=lambda x: abs(label_list.index(x) - label_id)
            )

            candidates = [
                f"Prediction: the two sentences are {label}"
                for label in sorted_labels
            ]

            output_item = {
                "text1": f"sentence: {text1}",
                "text2": f"sentence: {text2}",
                "candidates": candidates
            }
            outfile.write(json.dumps(output_item, ensure_ascii=False) + "\n")


# convert_to_rank_list_Devign("../dataset/Devign/test.jsonl", "../reward_dataset/Devign/test.jsonl")
# convert_to_rank_list_sst2("../dataset/sst2/train.jsonl", "../reward_dataset/sst2/train.jsonl")
# convert_to_rank_list_AGNews("../dataset/AGNews/valid.jsonl", "../reward_dataset/AGNews/valid.jsonl")
# convert_to_rank_list_Emotion("../dataset/Emotion/valid.jsonl", "../reward_dataset/Emotion/valid.jsonl")
# convert_to_rank_list_sst5("../dataset/sst5/valid.jsonl", "../reward_dataset/sst5/valid.jsonl")
# convert_to_rank_list_CoLA("../dataset/CoLA/train.jsonl", "../reward_dataset/CoLA/train.jsonl")
# convert_to_rank_list_BCB("../dataset/BigCloneBench/test.jsonl", "../reward_dataset/BigCloneBench/test.jsonl")
convert_to_rank_list_MRPC("../dataset/MRPC/train.jsonl", "../reward_dataset/MRPC/train.jsonl")
