import math

# Helper functions for matrix operations in pure Python (no external dependencies required)
def matmul(A, B):
    """Multiplies matrix A (m x n) by matrix B (n x p)"""
    m, n = len(A), len(A[0])
    p = len(B[0])
    result = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            result[i][j] = sum(A[i][k] * B[k][j] for k in range(n))
    return result

def transpose(matrix):
    """Transposes a matrix"""
    return [list(row) for row in zip(*matrix)]

def softmax(vector):
    """Applies softmax activation function to a 1D vector"""
    exp_vector = [math.exp(x) for x in vector]
    sum_exp = sum(exp_vector)
    return [x / sum_exp for x in exp_vector]

def main():
    print("=== Transformer Self-Attention Mechanism Demonstration ===\n")
    
    # Input sentence: "Yapay zeka harikadır" (AI is wonderful)
    words = ["Yapay", "zeka", "harikadır"]
    print(f"Input Sentence: {' '.join(words)}")
    
    # 1. Input Embeddings (X)
    # Each word is represented as a 4-dimensional vector (d_model = 4)
    X = [
        [1.0, 0.0, 1.0, 0.0],  # Embedding for "Yapay"
        [0.0, 2.0, 0.0, 1.0],  # Embedding for "zeka"
        [1.0, 1.0, 0.0, 2.0]   # Embedding for "harikadır"
    ]
    
    # 2. Projection Weights (W_Q, W_K, W_V)
    # In a trained Transformer, these weights are learned. Dimension: 4 x 3 (d_model x d_k)
    W_Q = [
        [0.5, 0.1, 0.2],
        [0.1, 0.6, 0.1],
        [0.2, 0.1, 0.7],
        [0.3, 0.2, 0.1]
    ]
    
    W_K = [
        [0.4, 0.2, 0.1],
        [0.1, 0.5, 0.2],
        [0.3, 0.1, 0.6],
        [0.2, 0.3, 0.1]
    ]
    
    W_V = [
        [0.7, 0.1, 0.3],
        [0.2, 0.8, 0.1],
        [0.1, 0.2, 0.9],
        [0.4, 0.3, 0.2]
    ]
    
    # 3. Calculate Queries (Q), Keys (K), and Values (V)
    # Q = X * W_Q, K = X * W_K, V = X * W_V
    Q = matmul(X, W_Q)
    K = matmul(X, W_K)
    V = matmul(X, W_V)
    
    print("\n--- Step 1: Computed Q, K, V Matrices ---")
    for i, word in enumerate(words):
        print(f"'{word}' -> Q: {[round(x,2) for x in Q[i]]} | K: {[round(x,2) for x in K[i]]} | V: {[round(x,2) for x in V[i]]}")
        
    # 4. Calculate Attention Scores (Q * K^T)
    # This determines how much focus each word places on other words
    K_T = transpose(K)
    scores = matmul(Q, K_T)
    
    print("\n--- Step 2: Raw Attention Scores (Dot Product of Q and K^T) ---")
    for i, row in enumerate(scores):
        print(f"'{words[i]}' scores with others: {[round(x,2) for x in row]}")
        
    # 5. Scale the scores by sqrt(d_k) to prevent vanishing gradients
    d_k = len(W_K[0])  # Dimension of keys (3)
    scaled_scores = [[cell / math.sqrt(d_k) for cell in row] for row in scores]
    
    # 6. Apply Softmax to get Attention Weights
    # This normalizes scores so they sum to 1, representing probability distribution
    attention_weights = [softmax(row) for row in scaled_scores]
    
    print("\n--- Step 3: Attention Weights (Softmax Applied) ---")
    print(f"{'':<12}" + "".join([f"{w:>12}" for w in words]))
    for i, row in enumerate(attention_weights):
        row_str = "".join([f"{round(val, 4):>12}" for val in row])
        print(f"{words[i]:<12}{row_str}")
        
    # 7. Calculate Weighted Sum of Values (Attention Output)
    # Output = Attention Weights * V
    output = matmul(attention_weights, V)
    
    print("\n--- Step 4: Final Context-Aware Representations (Output) ---")
    for i, word in enumerate(words):
        print(f"'{word}' representation: {[round(x, 3) for x in output[i]]}")
        
    print("\nExplanation: Unlike sequential RNNs, the Transformer calculated all relations simultaneously (in parallel).")
    print("The final representation of each word now contains contextual information from all other words based on attention weights.")

if __name__ == '__main__':
    main()