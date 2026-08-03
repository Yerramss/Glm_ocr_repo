# from modelscope import AutoProcessor, AutoModelForImageTextToText
# import torch
# # from glmocr import GlmOcr, parse
# # from glmocr.dataloader import PageLoader

# MODEL_PATH = "ZhipuAI/GLM-OCR"
# messages = [
#     {
#         "role": "user",
#         "content": [
#             {
#                 "type": "image",
#                 "url": "ingredient_products.jpeg"
#             },
#             {
#                 "type": "text",
#                 "text": """
#                             extract best by date and its bounding box 
#                             Extract the output in JSON Format:
#                             { "best by" : [], 
#                                tl: []
#                             }
#                         """
#             }
#         ],
#     }
# ]
# processor = AutoProcessor.from_pretrained(MODEL_PATH)
# model = AutoModelForImageTextToText.from_pretrained(
#     pretrained_model_name_or_path=MODEL_PATH,
#     torch_dtype="auto",
#     device_map="auto",
# )
# inputs = processor.apply_chat_template(
#     messages,
#     tokenize=True,
#     add_generation_prompt=True,
#     return_dict=True,
#     return_tensors="pt"
# ).to(model.device)
# # inputs.pop("token_type_ids", None)
# generated_ids = model.generate(**inputs, max_new_tokens=8192)
# # print("Generated IDS")
# # print(generated_ids.shape)
# output_text = processor.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)

# # output_text = processor.decode(generated_ids[0], skip_special_tokens=False)
# print(output_text)

from glmocr.config import load_config
from glmocr.dataloader import PageLoader
from glmocr.ocr_client import OCRClient
from glmocr.pipeline._common import extract_ocr_content   

config = load_config("glmocr/custom_config.yaml")
# print("config_details", config)

page_loader = PageLoader(config.pipeline.page_loader)
ocr_client = OCRClient(config.pipeline.ocr_api)

request_data = {
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "ingredients_product.jpeg"}
                },
                {
                    "type": "text",
                    "text": 'Extract all ingredients along with bounding boxes. Output JSON: {"ingredients": "","bbbox": ""}'
                }
            ]
        }
    ]
}


request_data = page_loader.build_request(request_data)

response, status_code = ocr_client.process(request_data)
if status_code == 200:
    content = extract_ocr_content(response)   
    print(content)
else:
    print("Error:", status_code, response)