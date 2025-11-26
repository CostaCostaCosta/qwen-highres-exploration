"""
Visual Tool Registry

Manages visual editing operations on PIL images, adapted from VTool-R1's
verl/tooluse/tools.py. Provides a clean API for tool execution.
"""

import cv2
import json
import uuid
from typing import Dict, Optional, List
from PIL import Image, ImageDraw


class VisualToolRegistry:
    """
    Registry that manages visual tools and image transformations.
    Keeps track of images by ID and provides a clean API for executing tools.
    """

    def __init__(self):
        self.images: Dict[str, Image.Image] = {}
        self._counter = 0

    def register(self, image: Image.Image) -> str:
        """Register an image and return its ID."""
        image_id = f"image_{self._counter}"
        self._counter += 1
        self.images[image_id] = image.copy()
        return image_id

    def get(self, image_id: str) -> Optional[Image.Image]:
        """Get an image by ID."""
        return self.images.get(image_id)

    def get_all_ids(self) -> List[str]:
        """Get all registered image IDs."""
        return list(self.images.keys())

    # ===== TableQA / ChartQA Image Tools =====
    # These are adapted from verl/tooluse/tools.py

    def focus_on_columns_with_mask(
        self,
        image_id: str,
        columns_to_focus_on: List[str],
        all_columns_bounding_boxes: Dict[str, Dict[str, float]]
    ) -> str:
        """
        Focus on specific columns by masking out others.
        Returns the ID of the newly created image.
        """
        image = self.get(image_id)
        if image is None:
            raise ValueError(f"Image {image_id} not found")

        image = image.copy()

        if len(all_columns_bounding_boxes) == 0 or len(columns_to_focus_on) == 0:
            new_id = self.register(image)
            return new_id

        draw = ImageDraw.Draw(image, "RGBA")
        columns_to_mask = [col for col in all_columns_bounding_boxes.keys()
                          if col not in columns_to_focus_on]

        if len(columns_to_mask) == len(all_columns_bounding_boxes):
            new_id = self.register(image)
            return new_id

        for column_name in columns_to_mask:
            column_bbox = all_columns_bounding_boxes[column_name]
            x1 = int(column_bbox['x1'] + 2)
            y1 = int(column_bbox['y1'] + 2)
            x2 = int(column_bbox['x2'] - 2)
            y2 = int(column_bbox['y2'] - 2)
            draw.rectangle(((x1, y1), (x2, y2)), fill="white")

        new_id = self.register(image)
        return new_id

    def focus_on_rows_with_mask(
        self,
        image_id: str,
        rows_to_focus_on: List[str],
        all_rows_bounding_boxes: Dict[str, Dict[str, float]]
    ) -> str:
        """
        Focus on specific rows by masking out others.
        Returns the ID of the newly created image.
        """
        image = self.get(image_id)
        if image is None:
            raise ValueError(f"Image {image_id} not found")

        image = image.copy()

        if len(rows_to_focus_on) == 0 or len(all_rows_bounding_boxes) == 0:
            new_id = self.register(image)
            return new_id

        draw = ImageDraw.Draw(image, "RGBA")
        rows_to_mask = [row for row in list(all_rows_bounding_boxes.keys())[1:]
                       if row not in rows_to_focus_on]

        if len(rows_to_mask) == len(all_rows_bounding_boxes) - 1:
            new_id = self.register(image)
            return new_id

        for row_starter in rows_to_mask:
            if row_starter == list(all_rows_bounding_boxes.keys())[0]:
                continue
            row_bbox = all_rows_bounding_boxes[row_starter]
            x1 = int(row_bbox['x1'] + 2)
            y1 = int(row_bbox['y1'] + 2)
            x2 = int(row_bbox['x2'] - 2)
            y2 = int(row_bbox['y2'] - 2)
            draw.rectangle(((x1, y1), (x2, y2)), fill="white")

        new_id = self.register(image)
        return new_id

    def focus_on_columns_with_draw(
        self,
        image_id: str,
        columns_to_focus_on: List[str],
        all_columns_bounding_boxes: Dict[str, Dict[str, float]]
    ) -> str:
        """
        Focus on specific columns by drawing red boxes around them.
        Returns the ID of the newly created image.
        """
        image = self.get(image_id)
        if image is None:
            raise ValueError(f"Image {image_id} not found")

        image = image.copy()

        if len(all_columns_bounding_boxes) == 0 or len(columns_to_focus_on) == 0:
            new_id = self.register(image)
            return new_id

        draw = ImageDraw.Draw(image, "RGBA")

        for column_name in columns_to_focus_on:
            column_bbox = all_columns_bounding_boxes[column_name]
            x1 = int(column_bbox['x1'] + 2)
            y1 = int(column_bbox['y1'] + 2)
            x2 = int(column_bbox['x2'] - 2)
            y2 = int(column_bbox['y2'] - 2)
            thickness = 5
            draw.rectangle(((x1, y1), (x2, y2)), outline="red", width=thickness)

        new_id = self.register(image)
        return new_id

    def focus_on_columns_with_highlight(
        self,
        image_id: str,
        columns_to_focus_on: List[str],
        all_columns_bounding_boxes: Dict[str, Dict[str, float]]
    ) -> str:
        """
        Focus on specific columns by adding transparent red highlight.
        Returns the ID of the newly created image.
        """
        image = self.get(image_id)
        if image is None:
            raise ValueError(f"Image {image_id} not found")

        if len(all_columns_bounding_boxes) == 0 or len(columns_to_focus_on) == 0:
            new_id = self.register(image.copy())
            return new_id

        mask = image.convert('RGBA').copy()
        mask_draw = ImageDraw.Draw(mask)

        for column_name in columns_to_focus_on:
            column_bbox = all_columns_bounding_boxes[column_name]
            x1 = int(column_bbox['x1'] + 2)
            y1 = int(column_bbox['y1'] + 2)
            x2 = int(column_bbox['x2'] - 2)
            y2 = int(column_bbox['y2'] - 2)
            mask_draw.rectangle(((x1, y1), (x2, y2)), fill=(255, 0, 0, 50))

        image_with_focused_columns = Image.alpha_composite(image.convert('RGBA'), mask)
        new_id = self.register(image_with_focused_columns)
        return new_id

    # Additional tools for rows and x/y values can be added similarly...
    # For brevity, I'm including the essential ones. The full set can be copied from tools.py
