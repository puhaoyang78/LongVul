"""RGCL tokenizer and its CodeBERT sequence-classification head used by LeanCode."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, RobertaModel, RobertaTokenizerFast
from transformers.models.roberta.modeling_roberta import RobertaClassificationHead

from .config import BACKBONES


def pretrained_source(backbone, model_source=None):
    model_id, revision = BACKBONES[backbone]
    return (model_source, {}) if model_source is not None else (model_id, {"revision": revision})


def load_tokenizer(backbone, model_source=None):
    source, options = pretrained_source(backbone, model_source)
    return RobertaTokenizerFast.from_pretrained(source, trim_offsets=False, **options)


class CodeClassifier(nn.Module):
    def __init__(self, source):
        super().__init__()
        config = AutoConfig.from_pretrained(source, local_files_only=True)
        self.encoder = RobertaModel.from_pretrained(source, config=config, attn_implementation="eager",
                                                    add_pooling_layer=False, local_files_only=True)
        # The RGCL baseline consumes this draw before constructing the RoBERTa head.
        self.classifier = nn.Linear(config.hidden_size, 1)
        with torch.random.fork_rng(devices=[]):
            head_config = type(config).from_dict(config.to_dict())
            head_config.num_labels = 1
            self.classifier = RobertaClassificationHead(head_config)
            for layer in self.classifier.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=config.initializer_range)
                    nn.init.zeros_(layer.bias)

    def forward(self, ids, mask, *, labels=None):
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        logits = self.classifier(states[:, :1])[:, 0]
        result = dict(logits=logits, probability=logits.sigmoid())
        if labels is not None:
            result["loss"] = F.binary_cross_entropy_with_logits(logits, labels.float())
        return result
