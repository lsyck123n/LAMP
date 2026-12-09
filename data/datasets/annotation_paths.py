import os.path as osp


def resolve_text_annotation_dir(dataset_dir, dataset_name):
    """Prefer dataset-local annotations, then use the bundled IDEA captions."""
    dataset_text_dir = osp.join(dataset_dir, 'text')
    if osp.isdir(dataset_text_dir):
        return dataset_text_dir

    repository_root = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
    bundled_text_dir = osp.join(repository_root, 'QwenVL_Anno', dataset_name, 'text')
    if osp.isdir(bundled_text_dir):
        return bundled_text_dir

    return dataset_text_dir
