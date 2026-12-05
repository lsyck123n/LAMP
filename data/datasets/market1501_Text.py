from __future__ import absolute_import, division, print_function

import glob
import json
import os.path as osp
import re

from .bases_text import BaseImageDataset


class Market1501_Text(BaseImageDataset):
    """Three-modality Market1501 adapter with optional JSON captions.

    Expected directory structure::

        Market1501-MM/
            train/{RGB,NI,TI}/
            query/{RGB,NI,TI}/
            gallery/{RGB,NI,TI}/
            text/  # optional

    Images in the three modality directories are paired by filename. Text can
    either use prompt-only templates or per-image annotations selected by
    DATASETS.MARKET1501_USE_TEXT.
    """

    dataset_dir = "market1501"
    alternative_dataset_dirs = ("Market1501-MM", "market1501")
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    filename_pattern = re.compile(r"([-\d]+)_c(\d+)")

    def __init__(self, root="", verbose=True, cfg=None, pid_begin=0, **kwargs):
        super(Market1501_Text, self).__init__()
        if cfg is None:
            raise ValueError("Market1501_Text requires cfg for text prompt settings")

        root = osp.abspath(osp.expanduser(root))
        # Support ROOT_DIR=<dataset itself>, the confirmed Market1501-MM folder
        # name, and the earlier lowercase market1501 convention.
        if all(osp.isdir(osp.join(root, split)) for split in ("train", "query", "gallery")):
            self.dataset_dir = root
        else:
            candidates = [osp.join(root, name) for name in self.alternative_dataset_dirs]
            self.dataset_dir = next(
                (candidate for candidate in candidates if osp.isdir(candidate)), candidates[0]
            )
        self.train_dir = osp.join(self.dataset_dir, "train")
        self.query_dir = osp.join(self.dataset_dir, "query")
        self.gallery_dir = osp.join(self.dataset_dir, "gallery")
        self.pid_begin = pid_begin
        self.prompt = "X " * cfg.MODEL.TEXT_PROMPT if cfg.MODEL.TEXT_PROMPT > 0 else ""
        self.prefix = cfg.MODEL.PREFIX
        self.use_text_annotations = cfg.DATASETS.MARKET1501_USE_TEXT
        configured_text_dir = cfg.DATASETS.MARKET1501_TEXT_DIR.strip()
        if not configured_text_dir:
            self.text_dir = osp.join(self.dataset_dir, "text")
        elif osp.isabs(osp.expanduser(configured_text_dir)):
            self.text_dir = osp.abspath(osp.expanduser(configured_text_dir))
        else:
            self.text_dir = osp.join(self.dataset_dir, configured_text_dir)
        self.prompt_only_triplet = self._build_prompt_only_triplet()

        if self.use_text_annotations:
            print("~~~~~~~[Market1501] Loading per-image text from JSON.~~~~~~~")
        elif self.prefix:
            print("~~~~~~~[Market1501] Using modality prompt-only text.~~~~~~~")
        else:
            print("~~~~~~~[Market1501] Using generic prompt-only text.~~~~~~~")

        self._check_before_run()
        train = self._process_dir(self.train_dir, "train", relabel=True)
        query = self._process_dir(self.query_dir, "query", relabel=False)
        gallery = self._process_dir(self.gallery_dir, "gallery", relabel=False)

        if verbose:
            print("=> Three-modality Market1501 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = \
            self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = \
            self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = \
            self.get_imagedata_info(self.gallery)

    def _build_prompt_only_triplet(self):
        if self.prefix:
            rgb_text = (
                "An image of a " + self.prompt
                + "person in the visible spectrum, capturing natural colors and fine details."
            )
            ni_text = (
                "An image of a " + self.prompt
                + "person in the near infrared spectrum, capturing contrasts and surface reflectance."
            )
            ti_text = (
                "An image of a " + self.prompt
                + "person in the thermal infrared spectrum, capturing heat emissions as temperature gradients."
            )
        else:
            generic_text = "An image of a " + self.prompt + "person."
            rgb_text = generic_text
            ni_text = generic_text
            ti_text = generic_text
        return rgb_text, ni_text, ti_text

    def _modality_prefix(self, modality):
        prefixes = {
            "RGB": (
                "An image of a " + self.prompt
                + "person in the visible spectrum, capturing natural colors and fine details: "
            ),
            "NI": (
                "An image of a " + self.prompt
                + "person in the near infrared spectrum, capturing contrasts and surface reflectance: "
            ),
            "TI": (
                "An image of a " + self.prompt
                + "person in the thermal infrared spectrum, capturing heat emissions as temperature gradients: "
            ),
        }
        return prefixes[modality]

    @staticmethod
    def _annotation_index(annotation_data, json_path):
        """Normalize existing list and mapping JSON formats by image basename."""
        if isinstance(annotation_data, dict):
            items = annotation_data.items()
        elif isinstance(annotation_data, list):
            items = []
            for entry in annotation_data:
                if not isinstance(entry, dict) or "item" not in entry:
                    raise RuntimeError(
                        "Invalid annotation entry in '{}'; expected item/description objects".format(
                            json_path
                        )
                    )
                items.append((entry["item"], entry.get("description", "")))
        else:
            raise RuntimeError(
                "Invalid annotation format in '{}'; expected a list or mapping".format(json_path)
            )

        index = {}
        for image_name, description in items:
            if isinstance(description, dict):
                description = description.get("description", "")
            key = osp.basename(str(image_name))
            value = str(description).strip()
            if not key or not value:
                raise RuntimeError(
                    "Empty image name or description in '{}'".format(json_path)
                )
            if key in index:
                raise RuntimeError(
                    "Duplicate text annotation for '{}' in '{}'".format(key, json_path)
                )
            index[key] = value
        return index

    def _annotation_path(self, split_name, modality):
        candidates = [osp.join(self.text_dir, "{}_{}.json".format(split_name, modality))]
        if split_name in {"query", "gallery"}:
            candidates.append(osp.join(self.text_dir, "test_{}.json".format(modality)))
        return next((path for path in candidates if osp.isfile(path)), candidates[0])

    def _load_split_annotations(self, split_name):
        annotations = {}
        for modality in ("RGB", "NI", "TI"):
            json_path = self._annotation_path(split_name, modality)
            if not osp.isfile(json_path):
                raise RuntimeError(
                    "Text annotations are enabled, but '{}' is missing".format(json_path)
                )
            with open(json_path, "r", encoding="utf-8") as handle:
                annotation_data = json.load(handle)
            annotations[modality] = self._annotation_index(annotation_data, json_path)
        return annotations

    def _text_triplet_for_image(self, image_name, annotations):
        if annotations is None:
            return self.prompt_only_triplet

        texts = []
        for modality in ("RGB", "NI", "TI"):
            description = annotations[modality].get(image_name)
            if description is None:
                raise RuntimeError(
                    "Missing {} text annotation for '{}'".format(modality, image_name)
                )
            texts.append(self._modality_prefix(modality) + description if self.prefix else description)
        return tuple(texts)

    def _check_before_run(self):
        if not osp.isdir(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        for split_dir in (self.train_dir, self.query_dir, self.gallery_dir):
            for modality in ("RGB", "NI", "TI"):
                modality_dir = osp.join(split_dir, modality)
                if not osp.isdir(modality_dir):
                    raise RuntimeError("'{}' is not available".format(modality_dir))
        if self.use_text_annotations and not osp.isdir(self.text_dir):
            raise RuntimeError(
                "Market1501 text annotations are enabled, but '{}' is not available".format(
                    self.text_dir
                )
            )

    def _list_rgb_images(self, split_dir):
        rgb_dir = osp.join(split_dir, "RGB")
        paths = []
        for extension in self.image_extensions:
            paths.extend(glob.glob(osp.join(rgb_dir, extension)))
        return sorted(paths)

    def _parse_pid_camid(self, image_name):
        match = self.filename_pattern.search(image_name)
        if match is None:
            raise RuntimeError(
                "Cannot parse pid/camera from Market1501 filename: {}".format(image_name)
            )
        return int(match.group(1)), int(match.group(2))

    def _process_dir(self, split_dir, split_name, relabel=False):
        rgb_paths = self._list_rgb_images(split_dir)
        if not rgb_paths:
            raise RuntimeError("No images found in '{}'".format(osp.join(split_dir, "RGB")))

        pid_container = set()
        for rgb_path in rgb_paths:
            pid, _ = self._parse_pid_camid(osp.basename(rgb_path))
            if pid != -1:
                pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        annotations = self._load_split_annotations(split_name) if self.use_text_annotations else None
        dataset = []
        for rgb_path in rgb_paths:
            image_name = osp.basename(rgb_path)
            pid, camid = self._parse_pid_camid(image_name)
            if pid == -1:
                continue

            ni_path = osp.join(split_dir, "NI", image_name)
            ti_path = osp.join(split_dir, "TI", image_name)
            missing = [path for path in (ni_path, ti_path) if not osp.isfile(path)]
            if missing:
                raise RuntimeError(
                    "Missing paired modality image(s) for '{}': {}".format(
                        image_name, ", ".join(missing)
                    )
                )

            camid -= 1
            if camid < 0:
                raise RuntimeError("Invalid camera id in filename: {}".format(image_name))
            if relabel:
                pid = pid2label[pid]

            rgb_text, ni_text, ti_text = self._text_triplet_for_image(
                image_name, annotations
            )
            image_paths = (rgb_path, ni_path, ti_path)
            dataset.append(
                (
                    image_paths,
                    self.pid_begin + pid,
                    camid,
                    1,
                    rgb_text,
                    ni_text,
                    ti_text,
                )
            )

        return dataset
