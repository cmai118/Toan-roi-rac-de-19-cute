import EpinetLean.Basic
import Mathlib.Combinatorics.SimpleGraph.Finite

set_option linter.style.header false

/-!
# Định lý T1 cho dự án EpiNet (M6)
-/

namespace EpiNet

/-- T1: Định lý bắt tay — Tổng bậc các đỉnh trong đồ thị vô hướng bằng 2 lần số cạnh -/
theorem T1_handshaking {n : ℕ} (G : SimpleGraph (Fin n))
    [DecidableRel G.Adj] [Fintype G.edgeSet] :
    (∑ v : Fin n, G.degree v) = 2 * G.edgeFinset.card := by
  exact G.sum_degrees_eq_twice_card_edges

end EpiNet
