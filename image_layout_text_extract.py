# from glmocr.layout.layout_detector import PPDocLayoutDetector
# from glmocr.config import load_config   # exact loader name to verify once installed

# config = load_config("../vlm_custom_config.yaml")
# print(config)
# detector = PPDocLayoutDetector(config)
# regions = detector.detect("ingredient_products.jpeg")

# for r in regions:
#     print(r)
#working code to extract the text and bounding box details

import glmocr 
import yaml
# with open("glmocr/custom_config.yaml", "r") as file:
#     data = yaml.safe_load(file)

parser = glmocr.GlmOcr(config_path="glmocr/custom_config.yaml")
result = parser.parse("ingredients_product.jpeg")
# print(result.markdown_result)
"""code to save the json output to a file """
import json
# print("result with bounding boxes")
# json_path = result.json_result
data_json = json.dumps(result.json_result[0],indent=4)
print(data_json)

# torch vision
#writing the json result into image_bbox.json
# with open('image_bbox.json','w') as f:
#     json.dump(result.json_result, f, ensure_ascii=False, indent=4)

""" code to draw the bbboxes on the image"""
# import json
# import json
# import torch
# from PIL import Image, ImageDraw
# from torchvision.io import read_image
# from torchvision.utils import draw_bounding_boxes
# from torchvision.transforms.functional import to_pil_image

# # json_path = "image_bbox.json"
# output_path = "output_with_boxes_and_polygons.png"

# # Read image using TorchVision
# image_tensor = read_image('ingredients_product.jpeg') 

# _, image_height, image_width = image_tensor.shape


# elements = json_path[0]


# def denormalize_bbox(bbox, image_width, image_height):
#     x1, y1, x2, y2 = bbox

#     return [
#         int(x1 / 1000 * image_width),
#         int(y1 / 1000 * image_height),
#         int(x2 / 1000 * image_width),
#         int(y2 / 1000 * image_height),
#     ]


# def denormalize_polygon(polygon, image_width, image_height):
#     return [
#         (
#             int(x / 1000 * image_width),
#             int(y / 1000 * image_height),
#         )
#         for x, y in polygon
#     ]


# boxes = []
# labels = []

# for item in elements:
#     bbox = item.get("bbox_2d")

#     if bbox:
#         real_bbox = denormalize_bbox(
#             bbox,
#             image_width,
#             image_height
#         )

#         boxes.append(real_bbox)
#         labels.append(item.get("label", "unknown"))


# # Draw rectangular boxes using TorchVision
# if boxes:
#     boxes_tensor = torch.tensor(boxes, dtype=torch.float)

#     image_tensor = draw_bounding_boxes(
#         image=image_tensor,
#         boxes=boxes_tensor,
#         labels=labels,
#         width=3
#     )


# # Convert TorchVision tensor to PIL image for polygon drawing
# image_pil = to_pil_image(image_tensor)
# draw = ImageDraw.Draw(image_pil)


# # Draw polygons using PIL
# for item in elements:
#     polygon = item.get("polygon")

#     if polygon:
#         points = denormalize_polygon(
#             polygon,
#             image_width,
#             image_height
#         )

#         draw.line(
#             points + [points[0]],
#             fill="blue",
#             width=3
#         )


# image_pil.save(output_path)

# print(f"Saved image to: {output_path}")