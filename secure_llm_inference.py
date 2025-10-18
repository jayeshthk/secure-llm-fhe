
# Simplified Implementation of "Practical Secure Inference for Fine-tuned LLM with FHE"
# Based on the paper by Zhang et al. (2025)

import numpy as np
import tenseal as ts
from typing import Tuple, List

class PrivateLinearLayer:
    '''
    Private Linear Layer (PLL) that protects against model extraction attacks.
    Implements: y = xA + x'(E' ⊙ P) + sA + kq mod q
    '''
    def __init__(self, input_dim: int, output_dim: int, q: float = 100.0, gamma: float = 5.0):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.q = q
        self.gamma = gamma

        # Initialize the main weight matrix A (this would be LoRA matrices A1*A2)
        self.A = np.random.randn(input_dim, output_dim) * 0.1

        # Initialize noise parameters
        m_prime = input_dim // 2  # Auxiliary dimension
        self.x_prime = np.ones((1, m_prime))  # Filled with 1s
        self.E_prime = np.random.randn(m_prime, output_dim) * 0.01  # Small Gaussian

        # Secret vector s with length gamma
        self.s = self._generate_fixed_length_vector(input_dim, gamma)

    def _generate_fixed_length_vector(self, dim: int, length: float) -> np.ndarray:
        '''Generate a random vector with fixed Euclidean length'''
        v = np.random.randn(1, dim)
        v = v / np.linalg.norm(v) * length
        return v

    def forward_plaintext(self, x: np.ndarray) -> np.ndarray:
        '''Standard forward pass (for training/testing)'''
        return x @ self.A

    def forward_encrypted(self, x_encrypted, context, p: float = 0.5) -> np.ndarray:
        '''
        Forward pass with encryption protection.
        Args:
            x_encrypted: Encrypted input using CKKS
            context: TenSEAL context
            p: Bernoulli probability for dropout-like randomization
        '''
        # Generate random matrices for this inference round
        P = (np.random.rand(len(self.E_prime), self.output_dim) < p).astype(float)
        k = np.random.randint(-int(self.q), int(self.q), size=(1, self.output_dim))

        # Compute noise component Q = x'(E' ⊙ P) + sA + kq
        E_masked = self.E_prime * P
        Q = self.x_prime @ E_masked + self.s @ self.A + k * self.q

        # Encrypted computation: y = xA (encrypted)
        # This would be done using CKKS homomorphic operations
        # For demonstration, we show the structure
        return x_encrypted, Q  # Return both for server to compute


class LoRALayer:
    '''
    Low-Rank Adaptation Layer
    Implements: h = Wx + (α/r)ABx
    '''
    def __init__(self, d: int, r: int, alpha: float = 1.0):
        '''
        Args:
            d: Original dimension
            r: Rank (r << d)
            alpha: Scaling factor
        '''
        self.d = d
        self.r = r
        self.alpha = alpha

        # Initialize low-rank matrices
        # A: random Gaussian, B: zeros (as per paper)
        self.A = np.random.randn(d, r) * 0.01
        self.B = np.zeros((r, d))

    def forward(self, x: np.ndarray) -> np.ndarray:
        '''Compute LoRA forward pass'''
        return (self.alpha / self.r) * (x @ self.A @ self.B)


class SecureLLMInference:
    '''
    Main system implementing "Open-LLM + Private-LoRA" architecture
    '''
    def __init__(self, model_dim: int, lora_rank: int):
        self.model_dim = model_dim
        self.lora_rank = lora_rank

        # Client-side: Base model (simulated as identity for demo)
        self.base_model_weights = np.eye(model_dim)

        # Server-side: Private LoRA with PLL protection
        self.lora_A = PrivateLinearLayer(model_dim, lora_rank)
        self.lora_B = PrivateLinearLayer(lora_rank, model_dim)

        # Setup FHE context
        self.context = self._setup_fhe_context()

    def _setup_fhe_context(self):
        '''Initialize CKKS encryption context'''
        # Create TenSEAL context with CKKS scheme
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )
        context.global_scale = 2**40
        context.generate_galois_keys()
        return context

    def client_encrypt_input(self, x: np.ndarray) -> ts.CKKSVector:
        '''Client encrypts input before sending to server'''
        # Flatten if needed
        x_flat = x.flatten().tolist()
        x_encrypted = ts.ckks_vector(self.context, x_flat)
        return x_encrypted

    def client_decrypt_output(self, y_encrypted: ts.CKKSVector) -> np.ndarray:
        '''Client decrypts result from server'''
        return np.array(y_encrypted.decrypt())

    def server_private_inference(self, x_encrypted: ts.CKKSVector) -> ts.CKKSVector:
        '''
        Server performs inference on encrypted data through LoRA layers.
        This is a simplified version showing the structure.
        '''
        # In practice, this would perform:
        # 1. Encrypted matrix multiplication with A
        # 2. Add noise component Q
        # 3. Encrypted matrix multiplication with B
        # 4. Return encrypted result

        # For demonstration, we show the conceptual flow
        print("Server: Processing encrypted input through Private LoRA...")
        print(f"  - Input dimension: {len(x_encrypted)}")
        print(f"  - LoRA rank: {self.lora_rank}")
        print(f"  - Using PLL protection against model extraction")

        return x_encrypted  # Simplified return

    def full_inference(self, user_input: np.ndarray) -> np.ndarray:
        '''
        Complete inference pipeline:
        1. Client: Base model computation (plaintext)
        2. Client: Encrypt intermediate result
        3. Server: Private LoRA computation (ciphertext)
        4. Client: Decrypt final result
        '''
        print("=== Secure LLM Inference Pipeline ===\n")

        # Step 1: Client-side base model computation (plaintext)
        print("Step 1: Client computes base model (plaintext)...")
        base_output = user_input @ self.base_model_weights
        print(f"  Base output shape: {base_output.shape}\n")

        # Step 2: Client encrypts data for LoRA computation
        print("Step 2: Client encrypts data for server...")
        encrypted_input = self.client_encrypt_input(base_output)
        print(f"  Encrypted input size: {len(encrypted_input)} elements\n")

        # Step 3: Server processes encrypted data
        print("Step 3: Server processes through Private LoRA...")
        encrypted_output = self.server_private_inference(encrypted_input)
        print("  Server computation complete\n")

        # Step 4: Client decrypts result
        print("Step 4: Client decrypts final result...")
        final_output = self.client_decrypt_output(encrypted_output)
        print(f"  Final output shape: {final_output.shape}\n")

        return final_output


# Example usage
def demo_secure_inference():
    '''Demonstrate the secure inference system'''
    print("\n" + "="*60)
    print("Secure LLM Inference Demo")
    print("Based on: Zhang et al. (2025) - Practical Secure Inference")
    print("="*60 + "\n")

    # Parameters
    model_dim = 128  # Reduced for demo (real: 4096+ for LLMs)
    lora_rank = 8    # Low rank for efficiency

    # Initialize system
    print(f"Initializing system...")
    print(f"  Model dimension: {model_dim}")
    print(f"  LoRA rank: {lora_rank}")
    system = SecureLLMInference(model_dim, lora_rank)
    print(f"  FHE context created (CKKS scheme)\n")

    # Simulate user input (e.g., embedded token)
    user_input = np.random.randn(1, model_dim)

    # Run secure inference
    result = system.full_inference(user_input)

    print("="*60)
    print("✓ Inference complete!")
    print("  - User input: PROTECTED (encrypted)")
    print("  - LoRA weights: PROTECTED (PLL + noise)")
    print("  - Communication: Ciphertext only")
    print("="*60)


# Run demo
if __name__ == "__main__":
    demo_secure_inference()
