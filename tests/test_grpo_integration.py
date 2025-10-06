"""
Integration tests for the full GRPO module with autograd.
"""

import pytest
import torch
import torch.nn as nn
from flashgrpo import GRPOCuBLASxTritonPacked


class SimpleTestModel(nn.Module):
    """Simple model for testing GRPO integration."""
    
    def __init__(self, vocab_size=1000, hidden_size=128, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        
        # Simple transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=8,
            dim_feedforward=hidden_size * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.ln_f = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=True)
        
        # Tie weights
        self.lm_head.weight = self.embedding.weight
        
    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        x = self.embedding(input_ids)
        
        # Simple causal masking
        seq_len = input_ids.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool),
            diagonal=1
        )
        
        hidden_states = self.transformer(x, mask=causal_mask)
        hidden_states = self.ln_f(hidden_states)
        
        result = type('Outputs', (), {})()
        if output_hidden_states:
            result.hidden_states = [hidden_states]
        result.logits = self.lm_head(hidden_states)
        
        return result
    
    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def test_model_and_data(device):
    """Create test model and sample data."""
    B, T, hidden_size, vocab_size = 2, 24, 128, 1000
    
    # Create model
    model = SimpleTestModel(vocab_size, hidden_size).to(device)
    if device == "cuda":
        model = model.to(torch.bfloat16)
    
    # Create sample data
    input_ids = torch.randint(1, vocab_size, (B, T), device=device)
    attention_mask = torch.ones_like(input_ids)
    
    # Completion mask - train on second half
    completion_mask = torch.zeros(B, T, dtype=torch.float32, device=device)
    completion_mask[:, T//2:] = 1.0
    
    old_logps = torch.randn(B, T, device=device, dtype=torch.float32) * 0.5 - 6.0
    advantages = torch.randn(B, device=device, dtype=torch.float32) * 0.5
    
    batch = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'completion_mask': completion_mask,
        'old_logps': old_logps,
        'advantages': advantages
    }
    
    return model, batch


class TestGRPOIntegration:
    """Test full GRPO integration with models and autograd."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_basic_integration(self, test_model_and_data):
        """Test basic GRPO integration with a simple model."""
        model, batch = test_model_and_data
        
        # Initialize GRPO
        grpo_op = GRPOCuBLASxTritonPacked(
            temperature=1.0,
            epsilon_low=0.2,
            epsilon_high=0.2
        )
        
        # Forward pass
        with torch.cuda.amp.autocast(enabled=False):
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                output_hidden_states=True
            )
            
            H = outputs.hidden_states[-1][:, :-1, :].contiguous()
            if torch.cuda.is_available():
                H = H.to(torch.bfloat16)
                
            W = model.get_output_embeddings().weight
            bias = model.get_output_embeddings().bias
            
            targets = batch['input_ids'][:, 1:].contiguous()
            old_logps = batch['old_logps'][:, :-1].contiguous()
            completion_mask = batch['completion_mask'][:, :-1].contiguous()
            advantages = batch['advantages']
            
            loss = grpo_op(H, W, input_ids=targets, old_logps=old_logps, completion_mask=completion_mask, advantages=advantages, bias=bias)
        
        # Check loss properties
        assert loss.dim() == 0
        assert torch.isfinite(loss).all()
        assert loss.requires_grad
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_backward_pass(self, test_model_and_data):
        """Test backward pass and gradient computation."""
        model, batch = test_model_and_data
        
        grpo_op = GRPOCuBLASxTritonPacked()
        
        # Get initial parameter states
        initial_params = [p.clone() for p in model.parameters()]
        
        # Forward and backward
        with torch.cuda.amp.autocast(enabled=False):
            outputs = model(batch['input_ids'], output_hidden_states=True)
            
            H = outputs.hidden_states[-1][:, :-1, :].contiguous()
            if torch.cuda.is_available():
                H = H.to(torch.bfloat16)
                
            W = model.get_output_embeddings().weight
            bias = model.get_output_embeddings().bias
            
            targets = batch['input_ids'][:, 1:].contiguous()
            old_logps = batch['old_logps'][:, :-1].contiguous()
            completion_mask = batch['completion_mask'][:, :-1].contiguous()
            advantages = batch['advantages']
            
            loss = grpo_op(H, W, input_ids=targets, old_logps=old_logps, completion_mask=completion_mask, advantages=advantages, bias=bias)
        
        # Backward pass
        loss.backward()
        
        # Check gradients exist and are finite
        grad_count = 0
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None, "Missing gradient"
                assert torch.isfinite(param.grad).all(), "Non-finite gradient"
                assert not torch.allclose(param.grad, torch.zeros_like(param.grad)), "Zero gradient"
                grad_count += 1
        
        assert grad_count > 0, "No gradients computed"
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_optimizer_step(self, test_model_and_data):
        """Test full training step with optimizer."""
        model, batch = test_model_and_data
        
        grpo_op = GRPOCuBLASxTritonPacked()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # Store initial parameters
        initial_params = [p.clone() for p in model.parameters() if p.requires_grad]
        
        # Training step
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast(enabled=False):
            outputs = model(batch['input_ids'], output_hidden_states=True)
            
            H = outputs.hidden_states[-1][:, :-1, :].contiguous()
            if torch.cuda.is_available():
                H = H.to(torch.bfloat16)
                
            W = model.get_output_embeddings().weight
            bias = model.get_output_embeddings().bias
            
            targets = batch['input_ids'][:, 1:].contiguous()
            old_logps = batch['old_logps'][:, :-1].contiguous()
            completion_mask = batch['completion_mask'][:, :-1].contiguous()
            advantages = batch['advantages']
            
            loss = grpo_op(H, W, input_ids=targets, old_logps=old_logps, completion_mask=completion_mask, advantages=advantages, bias=bias)
        
        loss.backward()
        optimizer.step()
        
        # Check parameters changed
        changed_params = 0
        for initial, current in zip(initial_params, [p for p in model.parameters() if p.requires_grad]):
            if not torch.allclose(initial, current, atol=1e-8):
                changed_params += 1
        
        assert changed_params > 0, "No parameters were updated"
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_kl_regularization(self, test_model_and_data):
        """Test KL regularization functionality."""
        model, batch = test_model_and_data
        
        # Create reference log probabilities
        ref_logps = torch.randn_like(batch['old_logps']) * 0.5 - 6.5
        
        grpo_op_no_kl = GRPOCuBLASxTritonPacked(beta=0.0)
        grpo_op_with_kl = GRPOCuBLASxTritonPacked(beta=0.1)
        
        with torch.cuda.amp.autocast(enabled=False):
            outputs = model(batch['input_ids'], output_hidden_states=True)
            
            H = outputs.hidden_states[-1][:, :-1, :].contiguous()
            if torch.cuda.is_available():
                H = H.to(torch.bfloat16)
                
            W = model.get_output_embeddings().weight
            targets = batch['input_ids'][:, 1:].contiguous()
            old_logps = batch['old_logps'][:, :-1].contiguous()
            completion_mask = batch['completion_mask'][:, :-1].contiguous()
            advantages = batch['advantages']
            ref_per_token_logps = ref_logps[:, :-1].contiguous()
            
            # Without KL
            loss_no_kl = grpo_op_no_kl(
                H, W, targets, old_logps, completion_mask, advantages
            )
            
            # With KL 
            loss_with_kl = grpo_op_with_kl(
                H, W, targets, old_logps, completion_mask, advantages,
                ref_per_token_logps=ref_per_token_logps
            )
        
        # KL regularization should change the loss
        assert not torch.allclose(loss_no_kl, loss_with_kl, atol=1e-6)
        assert torch.isfinite(loss_with_kl).all()
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_different_configurations(self, test_model_and_data):
        """Test different GRPO configurations."""
        model, batch = test_model_and_data
        
        configurations = [
            {"temperature": 0.5, "epsilon_low": 0.1, "epsilon_high": 0.1},
            {"temperature": 1.5, "epsilon_low": 0.3, "epsilon_high": 0.3},
            {"softcap": 10.0, "chunk_size": 256},
            {"delta": 2.0, "beta": 0.05}
        ]
        
        losses = []
        
        for config in configurations:
            grpo_op = GRPOCuBLASxTritonPacked(**config)
            
            with torch.cuda.amp.autocast(enabled=False):
                outputs = model(batch['input_ids'], output_hidden_states=True)
                
                H = outputs.hidden_states[-1][:, :-1, :].contiguous()
                if torch.cuda.is_available():
                    H = H.to(torch.bfloat16)
                    
                W = model.get_output_embeddings().weight
                targets = batch['input_ids'][:, 1:].contiguous()
                old_logps = batch['old_logps'][:, :-1].contiguous()
                completion_mask = batch['completion_mask'][:, :-1].contiguous()
                advantages = batch['advantages']
                
                loss = grpo_op(H, W, targets, old_logps, completion_mask, advantages)
                losses.append(loss)
        
        # All losses should be finite
        for loss in losses:
            assert torch.isfinite(loss).all()
            
        # Different configurations should generally give different results
        # (This is a weak test since some configs might coincidentally give similar results)
        assert len(set(f"{loss.item():.6f}" for loss in losses)) > 1
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_gradient_accumulation(self, test_model_and_data):
        """Test gradient accumulation across multiple batches."""
        model, batch = test_model_and_data
        
        grpo_op = GRPOCuBLASxTritonPacked()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # Multiple mini-batches
        num_accumulation_steps = 2
        total_loss = 0.0
        
        optimizer.zero_grad()
        
        for step in range(num_accumulation_steps):
            with torch.cuda.amp.autocast(enabled=False):
                outputs = model(batch['input_ids'], output_hidden_states=True)
                
                H = outputs.hidden_states[-1][:, :-1, :].contiguous()
                if torch.cuda.is_available():
                    H = H.to(torch.bfloat16)
                    
                W = model.get_output_embeddings().weight
                targets = batch['input_ids'][:, 1:].contiguous()
                old_logps = batch['old_logps'][:, :-1].contiguous()
                completion_mask = batch['completion_mask'][:, :-1].contiguous()
                advantages = batch['advantages']
                
                loss = grpo_op(H, W, targets, old_logps, completion_mask, advantages)
                
                # Scale loss for accumulation
                scaled_loss = loss / num_accumulation_steps
                scaled_loss.backward()
                
                total_loss += loss.item()
        
        # Check gradients accumulated
        grad_norms = []
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                grad_norms.append(param.grad.norm().item())
        
        assert len(grad_norms) > 0
        assert all(norm > 0 for norm in grad_norms)
        
        optimizer.step()


if __name__ == "__main__":
    pytest.main([__file__])
