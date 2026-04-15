import os, re

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

_WS = re.compile(r"\s+")
_TAIL = re.compile(r"\s+and\s+1\s*=\s*1\s*$", re.IGNORECASE)
_PUNCT = re.compile(r"\s*([(),=])\s*")


def preprocess_nl(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def preprocess_sql(s: str) -> str:
    s = s.strip().lower()
    s = _TAIL.sub("", s)
    s = _PUNCT.sub(r" \1 ", s)
    s = _WS.sub(" ", s).strip()
    return s


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        self.split = split
        self.is_test = (split == "test")
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.bos_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_lines = [preprocess_nl(x) for x in load_lines(os.path.join(data_folder, f"{split}.nl"))]
        self.encoder_ids = [
            tokenizer(x, add_special_tokens=True).input_ids for x in nl_lines
        ]
        if self.is_test:
            self.sql_ids = None
        else:
            sql_lines = [preprocess_sql(x) for x in load_lines(os.path.join(data_folder, f"{split}.sql"))]
            self.sql_ids = [
                tokenizer(x, add_special_tokens=True).input_ids for x in sql_lines
            ]

    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        enc = self.encoder_ids[idx]
        if self.is_test:
            return (enc,)
        sql = self.sql_ids[idx]
        dec_in = [self.bos_id] + sql[:-1]
        dec_tgt = sql
        return (enc, dec_in, dec_tgt)


def _pad(seqs):
    return pad_sequence(
        [torch.as_tensor(s, dtype=torch.long) for s in seqs],
        batch_first=True, padding_value=PAD_IDX,
    )


def normal_collate_fn(batch):
    enc_ids_list, dec_in_list, dec_tgt_list = zip(*batch)
    encoder_ids = _pad(enc_ids_list)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    decoder_inputs = _pad(dec_in_list)
    decoder_targets = _pad(dec_tgt_list)
    bos_id = dec_in_list[0][0]
    initial_decoder_inputs = torch.full((len(batch),), bos_id, dtype=torch.long)
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    enc_ids_list = [b[0] for b in batch]
    encoder_ids = _pad(enc_ids_list)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    # BOS id is constant; pull it from the dataset via a sentinel token on the first example
    # (the T5Dataset stores it, but we have no reference here). Use 32099 (<extra_id_0>).
    initial_decoder_inputs = torch.full((len(batch),), 32099, dtype=torch.long)
    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn
    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x
