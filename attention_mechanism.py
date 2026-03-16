#!/usr/bin/env python3
"""Attention mechanisms — scaled dot-product and multi-head."""
import math, random

def softmax(x):
    mx=max(x);e=[math.exp(v-mx) for v in x];s=sum(e)
    return [v/s for v in e]

def matmul(A,B):
    m,n,p=len(A),len(B),len(B[0])
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(p)] for i in range(m)]

def transpose(A): return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def scaled_dot_product_attention(Q, K, V):
    """Q,K,V: [seq_len, d_k]. Returns [seq_len, d_v]."""
    d_k = len(Q[0]); scores = matmul(Q, transpose(K))
    scale = math.sqrt(d_k)
    scores = [[v/scale for v in row] for row in scores]
    weights = [softmax(row) for row in scores]
    return matmul(weights, V)

def multi_head_attention(Q, K, V, n_heads=2):
    seq_len, d = len(Q), len(Q[0]); head_dim = d // n_heads
    outputs = []
    for h in range(n_heads):
        Qh = [[Q[i][h*head_dim+j] for j in range(head_dim)] for i in range(seq_len)]
        Kh = [[K[i][h*head_dim+j] for j in range(head_dim)] for i in range(seq_len)]
        Vh = [[V[i][h*head_dim+j] for j in range(head_dim)] for i in range(seq_len)]
        outputs.append(scaled_dot_product_attention(Qh, Kh, Vh))
    # Concatenate heads
    return [[v for head in outputs for v in head[i]] for i in range(seq_len)]

def main():
    random.seed(42)
    Q = [[random.random() for _ in range(4)] for _ in range(3)]
    K = [[random.random() for _ in range(4)] for _ in range(3)]
    V = [[random.random() for _ in range(4)] for _ in range(3)]
    out = scaled_dot_product_attention(Q, K, V)
    print(f"Attention output shape: {len(out)}x{len(out[0])}")

if __name__ == "__main__": main()
