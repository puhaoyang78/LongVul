"""LongVul sequence classification adapter for the Transformers ModernBERT model."""
from torch import nn
from transformers import AutoModelForSequenceClassification

from benchmark.data import BASELINE_WEIGHTS


class ModernBertDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.model,self.audit = AutoModelForSequenceClassification.from_pretrained(
            BASELINE_WEIGHTS/"modernbert",local_files_only=True,num_labels=2,attn_implementation="sdpa",
            reference_compile=False,output_loading_info=True)
        missing, unexpected = self.audit["missing_keys"], self.audit["unexpected_keys"]
        if (self.model.config.model_type != "modernbert" or self.audit["mismatched_keys"] or self.audit["error_msgs"] or
                any(not k.startswith(("head.","classifier.")) for k in missing) or
                any(not k.startswith(("head.","decoder.")) for k in unexpected)):
            raise ValueError(f"ModernBERT pretrained parameter mismatch: {self.audit}")

    def forward(self,batch,*,details=False):
        output = self.model(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"],
                            labels=batch.get("labels"))
        two = output.logits.float()
        logits = two[:,1]-two[:,0]
        result = dict(logits=logits,probability=logits.sigmoid())
        if output.loss is not None:
            result["loss"] = output.loss
        return result
