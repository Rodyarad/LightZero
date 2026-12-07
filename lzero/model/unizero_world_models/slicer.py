# Modified from https://github.com/eloialonso/iris/blob/main/src/models/slicer.py

import math
from typing import List

import torch
import torch.nn as nn


class Slicer(nn.Module):
    def __init__(self, max_blocks: int, block_mask: torch.Tensor) -> None:
        """
        Overview:
            Slicer module precomputes slices of indices for efficient selection of tokens.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_mask (:obj:`torch.Tensor`): A tensor mask indicating which blocks to keep.
        """
        super().__init__()
        self.block_size = block_mask.size(0)
        self.num_kept_tokens = block_mask.sum().long().item()
        kept_indices = torch.where(block_mask)[0].repeat(max_blocks)
        offsets = torch.arange(max_blocks).repeat_interleave(self.num_kept_tokens)
        self.indices = kept_indices + block_mask.size(0) * offsets

        print("precompute_slices() begin")
        self.cache = {}
        max_steps = max_blocks * self.block_size  # 5*17
        for num_steps in range(max_steps + 1):
            for prev_steps in range(max_steps + 1):
                total_steps = num_steps + prev_steps
                num_blocks = math.ceil(total_steps / self.block_size)  # self.block_size=17
                indices = self.indices[:num_blocks * self.num_kept_tokens]
                result = indices[torch.logical_and(prev_steps <= indices, indices < total_steps)] - prev_steps
                self.cache[(num_steps, prev_steps)] = result
        print("precompute_slices() done")

    def compute_slice(self, num_steps: int, prev_steps: int = 0) -> torch.Tensor:
        """
        Overview:
            Compute the slice of indices for the given number of steps and previous steps.
        Arguments:
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int`): The number of previous steps to consider.

        Returns:
            - torch.Tensor: The computed slice of indices.
        """
        return self.cache[(num_steps, prev_steps)]

    def forward(self, *args, **kwargs):
        """
        Overview:
            Forward method is not implemented for Slicer.
        """
        raise NotImplementedError


class Head(Slicer):
    def __init__(self, max_blocks: int, block_mask: torch.Tensor, head_module: nn.Module) -> None:
        """
        Overview:
            Head module extends Slicer to include a head module for processing sliced inputs.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_mask (:obj:`torch.Tensor`): A tensor mask indicating which blocks to keep.
            - head_module (:obj:`nn.Module`): The head module to process the sliced inputs.
        """
        super().__init__(max_blocks, block_mask)
        assert isinstance(head_module, nn.Module)
        self.head_module = head_module

    def forward(self, x: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        """
        Overview:
            Forward method processes the input tensor through the head module using computed slices.
        Arguments:
            - x (:obj:`torch.Tensor`): The input tensor.
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int | :obj:`torch.Tensor`): The number of previous steps to consider.
        Returns:
            - torch.Tensor: The processed tensor.
        """
        if isinstance(prev_steps, torch.Tensor):
            x_sliced = [x[i, self.compute_slice(num_steps, prev_steps[i].item())] for i in range(prev_steps.shape[0])]
            x_sliced = torch.cat(x_sliced, dim=0)
        elif isinstance(prev_steps, int):
            x_sliced = x[:, self.compute_slice(num_steps, prev_steps)]  # x is (B, T, E)
        return self.head_module(x_sliced)


class PolicyHeadCont(Slicer):
    def __init__(self, max_blocks: int, block_mask: torch.Tensor, head_module: nn.Module) -> None:
        """
        Overview:
            Head module extends Slicer to include a head module for processing sliced inputs. This head module
            is used for continuous action spaces.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_mask (:obj:`torch.Tensor`): A tensor mask indicating which blocks to keep.
            - head_module (:obj:`nn.Module`): The head module to process the sliced inputs.
        """
        super().__init__(max_blocks, block_mask)
        assert isinstance(head_module, nn.Module)
        self.head_module = head_module

    def forward(self, x: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        """
        Overview:
            Forward method processes the input tensor through the head module using computed slices.
        Arguments:
            - x (:obj:`torch.Tensor`): The input tensor.
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int | :obj:`torch.Tensor`): The number of previous steps to consider.
        Returns:
            - torch.Tensor: The processed tensor.
        """
        if isinstance(prev_steps, torch.Tensor):
            x_sliced = [x[i, self.compute_slice(num_steps, prev_steps[i].item())] for i in range(prev_steps.shape[0])]
            x_sliced = torch.cat(x_sliced, dim=0)
        elif isinstance(prev_steps, int):
            x_sliced = x[:, self.compute_slice(num_steps, prev_steps)]  # x is (B, T, E)

        output = self.head_module(x_sliced)

        # NOTE: The output is a dictionary with keys 'mu' and 'sigma'. We concatenate them to form a single tensor.
        # This is done to simplify the implementation of the model.
        output = torch.cat([output['mu'], output['sigma']], dim=-1)

        return output


class Embedder(nn.Module):
    def __init__(self, max_blocks: int, block_masks: List[torch.Tensor], embedding_tables: List[nn.Embedding]) -> None:
        """
        Overview:
            Embedder module for embedding tokens using multiple embedding tables and slicers.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_masks (:obj:`List[torch.Tensor]`): List of tensor masks indicating which blocks to keep.
            - embedding_tables (:obj:`List[nn.Embedding]`): List of embedding tables for tokens.
        """
        super().__init__()
        assert len(block_masks) == len(embedding_tables)
        assert (sum(block_masks) == 1).all()  # block mask are a partition of a block
        self.embedding_dim = embedding_tables[0].embedding_dim
        assert all([e.embedding_dim == self.embedding_dim for e in embedding_tables])
        self.embedding_tables = embedding_tables
        self.slicers = [Slicer(max_blocks, block_mask) for block_mask in block_masks]

    def forward(self, tokens: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        """
        Overview:
            Forward method embeds the tokens using the precomputed slices.
        Arguments:
            - tokens (:obj:`torch.Tensor`): The input tokens tensor.
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int`): The number of previous steps to consider.
        Returns:
            - torch.Tensor: The embedded tokens tensor.
        """
        assert tokens.ndim == 2  # x is (B, T)
        output = torch.zeros(*tokens.size(), self.embedding_dim, device=tokens.device)
        for slicer, emb in zip(self.slicers, self.embedding_tables):
            s = slicer.compute_slice(num_steps, prev_steps)
            output[:, s] = emb(tokens[:, s])
        return output


class AggregationHead(Slicer):
    def __init__(self, max_blocks: int, block_mask: torch.Tensor, head_module: nn.Module) -> None:
        """
        Overview:
            Head module extends Slicer to include a head module for processing sliced inputs.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_mask (:obj:`torch.Tensor`): A tensor mask indicating which blocks to keep.
            - head_module (:obj:`nn.Module`): The head module to process the sliced inputs.
        """
        super().__init__(max_blocks, block_mask)
        assert isinstance(head_module, nn.Module)
        self.head_module = head_module

    def forward(self, x: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        """
        Overview:
            Forward method processes the input tensor through the head module using computed slices.
        Arguments:
            - x (:obj:`torch.Tensor`): The input tensor.
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int | :obj:`torch.Tensor`): The number of previous steps to consider.
        Returns:
            - torch.Tensor: The processed tensor.
        """
        selected_token_indices = self.compute_slice(num_steps, prev_steps)
        selected_tokens = x[:, selected_token_indices, :]
        batch_size, num_selected_tokens, embed_dim = selected_tokens.shape
        num_timesteps = num_selected_tokens // self.num_kept_tokens
        if num_selected_tokens % self.num_kept_tokens != 0:
            selected_tokens = selected_tokens.new_zeros(batch_size, num_timesteps, self.num_kept_tokens, embed_dim)
        tokens_grouped_by_time = selected_tokens.view(batch_size, num_timesteps, self.num_kept_tokens, embed_dim)
        aggregated_tokens = tokens_grouped_by_time.sum(dim=2)

        return self.head_module(aggregated_tokens)
    
class AggregationPolicyHeadCont(Slicer):
    def __init__(self, max_blocks: int, block_mask: torch.Tensor, head_module: nn.Module) -> None:
        """
        Overview:
            Head module extends Slicer to include a head module for processing sliced inputs.
        Arguments:
            - max_blocks (:obj:`int`): The maximum number of blocks to process.
            - block_mask (:obj:`torch.Tensor`): A tensor mask indicating which blocks to keep.
            - head_module (:obj:`nn.Module`): The head module to process the sliced inputs.
        """
        super().__init__(max_blocks, block_mask)
        assert isinstance(head_module, nn.Module)
        self.head_module = head_module

    def forward(self, x: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        """
        Overview:
            Forward method processes the input tensor through the head module using computed slices.
        Arguments:
            - x (:obj:`torch.Tensor`): The input tensor.
            - num_steps (:obj:`int`): The number of steps to consider.
            - prev_steps (:obj:`int | :obj:`torch.Tensor`): The number of previous steps to consider.
        Returns:
            - torch.Tensor: The processed tensor.
        """
        selected_token_indices = self.compute_slice(num_steps, prev_steps)
        selected_tokens = x[:, selected_token_indices, :]
        batch_size, num_selected_tokens, embed_dim = selected_tokens.shape
        num_timesteps = num_selected_tokens // self.num_kept_tokens
        if num_selected_tokens % self.num_kept_tokens != 0:
            selected_tokens = selected_tokens.new_zeros(batch_size, num_timesteps, self.num_kept_tokens, embed_dim)
        tokens_grouped_by_time = selected_tokens.view(batch_size, num_timesteps, self.num_kept_tokens, embed_dim)
        aggregated_tokens = tokens_grouped_by_time.sum(dim=2)

        output = self.head_module(aggregated_tokens)

        output = torch.cat([output['mu'], output['sigma']], dim=-1)

        return output


class ClsTransformerHead(Slicer):
    """Pool the selected tokens of each timestep with a learned CLS token."""

    def __init__(
            self,
            max_blocks: int,
            block_mask: torch.Tensor,
            transformer_module: nn.Module,
            head_module: nn.Module,
            embed_dim: int,
            output_dim: int,
            continuous_policy: bool = False,
    ) -> None:
        super().__init__(max_blocks, block_mask)
        self.transformer_module = transformer_module
        self.head_module = head_module
        self.continuous_policy = continuous_policy
        self.output_dim = output_dim * (2 if continuous_policy else 1)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor, num_steps: int, prev_steps: int) -> torch.Tensor:
        selected = x[:, self.compute_slice(num_steps, prev_steps), :]
        batch_size, token_count, embed_dim = selected.shape
        if token_count % self.num_kept_tokens:
            raise ValueError("CLS head requires complete token groups for every timestep")
        num_blocks = token_count // self.num_kept_tokens
        if num_blocks == 0:
            return x.new_empty(batch_size, 0, self.output_dim)
        tokens = selected.reshape(batch_size * num_blocks, self.num_kept_tokens, embed_dim)
        cls = self.cls_token.expand(batch_size * num_blocks, -1, -1)
        cls_outputs = self.transformer_module(torch.cat((cls, tokens), dim=1))[:, 0]
        output = self.head_module(cls_outputs)
        if self.continuous_policy:
            output = torch.cat((output['mu'], output['sigma']), dim=-1)
        return output.reshape(batch_size, num_blocks, self.output_dim)
