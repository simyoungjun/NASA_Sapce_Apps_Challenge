import json

src = "data/data.json"
# src = "data/chunks_sub.json"

dst = "data/data_new.json"

with open(src, "r", encoding="utf-8") as f:
    data = json.load(f)   # data = [ {..}, {..}, ... ]

# data = data["chunks"]
# assert isinstance(data, list), "최상위가 리스트(배열)여야 합니다."

# for obj in data:
#     if isinstance(obj, dict) and "vector" in obj:
#         v = obj.pop("vector")
#         # 만약 { "values": [...] } 형태였다면 평탄화
#         if isinstance(v, dict) and "values" in v and isinstance(v["values"], list):
#             v = v["values"]
#         obj["embedding"] = v


for i, obj in enumerate(data):
    data[i]["paper_id"] = i


with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
