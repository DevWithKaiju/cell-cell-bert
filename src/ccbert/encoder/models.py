"""Encoder models for cell-cell relation classification.

A model is named ``{markup}-{classifier}``:

markup
    ``R`` (replacement): each cell mention is replaced by ``[CELL0]`` / ``[CELL1]``.
    ``B`` (boundary): each cell mention is wrapped with ``<E0>...</E0>`` / ``<E1>...</E1>``.
classifier
    ``CLS``: standard sequence classification on the [CLS] token.
    ``ENT``: concatenation of the two entity representations (R-BERT style without [CLS]).
    ``HYB``: [CLS] + the two entity representations (R-BERT, Wu & He 2019).

Entity representation: for ``R``, the mean of the hidden states of every ``[CELLn]`` token; for ``B``, the mean of
the hidden states between the first ``<En>`` and the first ``</En>``.
"""

import types

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, BertModel

BOUNDARY_TOKENS = ["<E0>", "<E1>", "</E0>", "</E1>"]
CELL_TOKENS = ["[CELL0]", "[CELL1]"]
MODEL_TYPES = [f"{m}-{c}" for m in ("R", "B") for c in ("CLS", "ENT", "HYB")]


class FCLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.1, use_activation=True):
        super().__init__()
        self.use_activation = use_activation
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(input_dim, output_dim)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.dropout(x)
        if self.use_activation:
            x = self.tanh(x)
        return self.linear(x)


class EntityClassifier(nn.Module):
    """ENT / HYB head on top of a BERT encoder."""

    def __init__(self, bert_model, tokenizer, markup, num_labels, dropout_rate=0.1, use_cls=True):
        super().__init__()
        self.bert = bert_model
        self.markup = markup
        self.use_cls = use_cls
        self.num_labels = num_labels
        hidden = self.bert.config.hidden_size
        ids = tokenizer.convert_tokens_to_ids
        if markup == "R":
            self.entity_tokens = [ids("[CELL0]"), ids("[CELL1]")]
        else:
            self.entity_tokens = [(ids("<E0>"), ids("</E0>")), (ids("<E1>"), ids("</E1>"))]
        # Attribute names are kept from the original implementation so that saved weights load unchanged
        self.cls_fc_layer = FCLayer(hidden, hidden, dropout_rate)
        self.entity_fc_layer = FCLayer(hidden, hidden, dropout_rate)
        self.label_classifier = FCLayer(hidden * (3 if use_cls else 2), num_labels, dropout_rate,
                                        use_activation=False)

    def _entity_vector(self, ids, states, token):
        """Mean hidden state of one entity in one sentence; zeros if the entity is missing (e.g. truncated)."""
        if self.markup == "R":
            idx = (ids == token).nonzero(as_tuple=True)[0]
            return states[idx].mean(dim=0) if len(idx) else torch.zeros_like(states[0])
        start, end = ((ids == t).nonzero(as_tuple=True)[0] for t in token)
        if len(start) == 0 or len(end) == 0 or end[0] - start[0] <= 1:
            return torch.zeros_like(states[0])
        return states[start[0] + 1:end[0]].mean(dim=0)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        states = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        entities = [torch.stack([self._entity_vector(input_ids[b], states[b], tok) for b in range(len(input_ids))])
                    for tok in self.entity_tokens]
        parts = [self.entity_fc_layer(e) for e in entities]
        if self.use_cls:
            parts = [self.cls_fc_layer(states[:, 0, :])] + parts
        logits = self.label_classifier(torch.cat(parts, dim=1))
        loss = nn.CrossEntropyLoss()(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}


def build_model(model_type: str, model_name_or_path: str, num_labels: int = 2, dropout_rate: float = 0.1):
    """Model and tokenizer for ``model_type`` (one of :data:`MODEL_TYPES`)."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}")
    markup, classifier = model_type.split("-")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokens = CELL_TOKENS if markup == "R" else BOUNDARY_TOKENS
    # The CPT checkpoints already contain their markup tokens
    if not all(t in tokenizer.all_special_tokens for t in tokens):
        tokenizer.add_special_tokens({"additional_special_tokens": tokens})

    if classifier == "CLS":
        config = AutoConfig.from_pretrained(model_name_or_path, num_labels=num_labels, hidden_dropout_prob=dropout_rate,
                                            attention_probs_dropout_prob=dropout_rate, classifier_dropout=dropout_rate)
        model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, config=config)
        model.resize_token_embeddings(len(tokenizer))
    else:
        bert = BertModel.from_pretrained(model_name_or_path)
        bert.resize_token_embeddings(len(tokenizer))
        model = EntityClassifier(bert, tokenizer, markup, num_labels, dropout_rate, use_cls=classifier == "HYB")

    # Tied/resized embeddings can be non-contiguous, which safetensors refuses to save
    original_state_dict = model.state_dict

    def contiguous_state_dict(self, *args, **kwargs):
        return {k: v.contiguous() for k, v in original_state_dict(*args, **kwargs).items()}

    model.state_dict = types.MethodType(contiguous_state_dict, model)
    return model, tokenizer
