# Example: Understanding the Secure LLM Inference System

## Component 1: Private Linear Layer (PLL)

The PLL is the core innovation that protects LoRA weights from model extraction attacks.

### Standard Linear Layer (Vulnerable)
```python
import numpy as np

class StandardLinearLayer:
    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim) * 0.1

    def forward(self, x):
        return x @ self.W

# VULNERABILITY: An attacker can extract W by querying with basis vectors
layer = StandardLinearLayer(10, 5)

# Attack: Query with e1 = [1,0,0,...,0]
e1 = np.zeros((1, 10))
e1[0, 0] = 1.0
output1 = layer.forward(e1)  # This reveals first column of W!

# Repeat for all basis vectors to extract entire W
# Complexity: O(n) queries
```

### Private Linear Layer (Protected)
```python
from secure_llm_inference import PrivateLinearLayer

# PLL adds noise that makes extraction LWE-hard
pll = PrivateLinearLayer(input_dim=10, output_dim=5, q=100.0, gamma=5.0)

# Even with same basis vector, output is different each time
e1 = np.zeros((1, 10))
e1[0, 0] = 1.0

output1 = pll.forward_plaintext(e1)  # Training/testing mode
# Encrypted mode would add random noise Q each time
# Q = x'(E' ⊙ P) + sA + kq
# Breaking this requires solving LWE (exponentially hard!)
```

## Component 2: LoRA (Low-Rank Adaptation)

LoRA reduces parameters from d² to 2*r*d where r << d.

### Example: Fine-tuning Efficiency
```python
# Standard fine-tuning: Update all parameters
d = 4096  # LLM hidden dimension
full_params = d * d  # = 16,777,216 parameters

# LoRA fine-tuning: Only update low-rank matrices
r = 8  # Rank
lora_params = 2 * r * d  # = 65,536 parameters

print(f"Parameter reduction: {full_params / lora_params:.1f}x")
# Output: Parameter reduction: 256.0x

# Storage reduction
print(f"Full model: {full_params * 4 / 1024**2:.1f} MB")
print(f"LoRA only: {lora_params * 4 / 1024**2:.1f} MB")
# Output: Full model: 64.0 MB, LoRA only: 0.25 MB
```

## Component 3: CKKS Homomorphic Encryption

CKKS allows computation on encrypted floating-point numbers.

### Basic CKKS Operations
```python
import tenseal as ts

# Setup encryption context
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60]
)
context.global_scale = 2**40
context.generate_galois_keys()

# Encrypt data
x = [1.5, 2.3, 3.7, 4.2]
x_enc = ts.ckks_vector(context, x)

# Homomorphic addition
y = [0.5, 1.2, 0.3, 1.8]
result_enc = x_enc + y  # Operates on encrypted data!

# Decrypt to verify
result = result_enc.decrypt()
print(f"Expected: {[a+b for a,b in zip(x,y)]}")
print(f"Got: {result}")
# Close match (approximate due to CKKS noise)

# Homomorphic multiplication
scalar = 2.0
result_enc = x_enc * scalar
result = result_enc.decrypt()
print(f"Expected: {[a*scalar for a in x]}")
print(f"Got: {result}")
```

## Complete Pipeline Example

### Step-by-Step Walkthrough
```python
from secure_llm_inference import SecureLLMInference
import numpy as np

# Initialize
system = SecureLLMInference(model_dim=128, lora_rank=8)

# User has sensitive input (e.g., medical query embedding)
user_input = np.random.randn(1, 128)
print(f"User input shape: {user_input.shape}")

# === CLIENT SIDE ===

# 1. Compute base model locally (no privacy risk)
base_output = user_input @ system.base_model_weights
print(f"Base output computed locally")

# 2. Encrypt before sending to server
encrypted_input = system.client_encrypt_input(base_output)
print(f"Input encrypted with CKKS")

# === TRANSMISSION ===
# Only encrypted data sent over network
# Server cannot see plaintext!

# === SERVER SIDE ===

# 3. Server computes on encrypted data through Private LoRA
# - Homomorphic matrix multiplication with A
# - Add noise component Q (different each time)
# - Homomorphic matrix multiplication with B
encrypted_output = system.server_private_inference(encrypted_input)
print(f"Server processed encrypted data")

# === TRANSMISSION ===
# Only encrypted result sent back

# === CLIENT SIDE ===

# 4. Client decrypts final result
final_output = system.client_decrypt_output(encrypted_output)
print(f"Final output shape: {final_output.shape}")

print("\n✓ Complete! User input and LoRA weights both protected!")
```

## Security Analysis

### Attack Scenario 1: Eavesdropper
- **Attack**: Intercept network traffic
- **Defense**: All transmission is CKKS encrypted
- **Result**: Attacker sees only ciphertexts (no plaintext)

### Attack Scenario 2: Malicious Server
- **Attack**: Server tries to log user inputs
- **Defense**: Server only receives encrypted data
- **Result**: Cannot access plaintext without client's secret key

### Attack Scenario 3: Model Extraction
- **Attack**: Query server many times to extract LoRA weights
- **Defense**: PLL adds noise, making extraction LWE-hard
- **Result**: Requires solving LWE (exponential time)

## Performance Considerations

### Why This is Fast (1.61s/token)

1. **Minimal Ciphertext Operations**:
   - Only LoRA matrices computed with FHE (~1% of parameters)
   - Base model computed in plaintext on client

2. **Optimized Packing**:
   - CKKS packs multiple values per ciphertext
   - Enables SIMD-style operations

3. **Low-Rank Advantage**:
   - LoRA rank r=8 vs dimension d=4096
   - Much fewer homomorphic multiplications

### Comparison with Full Encryption

| Method | Speed | Security |
|--------|-------|----------|
| Plaintext | 0.01s/token | ❌ No privacy |
| Full FHE (PUMA) | 200s/token | ✅ Full privacy |
| **This paper** | **1.61s/token** | ✅ **Full privacy** |

## Next Steps

1. **Integrate with Real LLM**:
   - Load ChatGLM2-6B or LLaMA model
   - Extract LoRA matrices from fine-tuned model

2. **Optimize CKKS Operations**:
   - Implement efficient rotation schemes
   - Use batching for multiple tokens

3. **Add Network Layer**:
   - REST API for client-server communication
   - Proper key exchange protocol

4. **Production Hardening**:
   - Error handling
   - Key management
   - Monitoring and logging
