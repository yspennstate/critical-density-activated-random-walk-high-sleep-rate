# The critical density of activated random walk on the line at high sleep rate

Zenodo: [doi:10.5281/zenodo.25627136](https://doi.org/10.5281/zenodo.25627136) (all versions).

Yitzchak Shmalo

In activated random walk on the integers, active particles perform independent simple random walks and fall asleep at rate λ when they are
alone. A sleeping particle wakes up when another particle arrives. There is a critical density ρ_c(λ) below which the system fixates, and
ρ_c(λ) → 1 as λ → ∞. The paper finds how fast.

- For every λ ≥ 1, e^(-2λ) / (6λ) ≤ 1 - ρ_c(λ) ≤ 4e² λ e^(-2λ).
- In a fully occupied interval with N - 1 sites, the probability that no particle ever leaves is an explicit sum over the gaps of a set.
- The same formula holds on every finite set and for every jump law, with ratios of determinants.

C. Hoffman, J. Richey and L. T. Rolla proved an exponential lower bound for 1 - ρ_c, and H. Kaufman and J. Meisel proved that
1 - ρ_c is smaller than every power of 1/λ ([arXiv:2512.00720](https://arxiv.org/abs/2512.00720)). The proof uses the density theorem of
C. Hoffman, T. Johnson and M. Junge ([arXiv:2406.01731](https://arxiv.org/abs/2406.01731)) and the superadditivity of N. Forien
([arXiv:2502.02579](https://arxiv.org/abs/2502.02579)). The power of λ in front of e^(-2λ) is open.

The paper is `paper/main.pdf`, with source `paper/main.tex`. The numbers in Sections 1, 6 and 7 come from the programs in `code/`:

| Program | Output | Content |
|---|---|---|
| `intervals.py` | `data/intervals.txt` | exact values on at most 7 sites, and the sample means in Table 1 |
| `general.py` | `data/general.txt` | the determinant formula for five jump laws |
| `roots.py` | `data/roots.txt` | zeros of the generating functions on at most 6 sites |
| `constant.py` | `data/constant.txt` | the constant 8.739 |

`general.py` and `roots.py` need NumPy. The other two need only the Python standard library.
