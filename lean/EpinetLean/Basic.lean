import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Data.Finset.Basic

namespace EpiNet

/-- Trạng thái của mỗi cá nhân trong mô hình SIR -/
inductive SIRState where
  | S : SIRState -- Khỏe, chưa nhiễm
  | I : SIRState -- Đang bệnh, có thể lây
  | R : SIRState -- Đã khỏi hoặc đã tiêm, miễn nhiễm
  deriving DecidableEq, Repr

/-- Cấu trúc bài toán tiêm chủng EpiNet (M1) -/
structure EpiNetInstance (n : ℕ) where
  G : SimpleGraph (Fin n)
  I₀ : Finset (Fin n)
  k : ℕ

/-- Tập đỉnh được chọn tiêm chủng hợp lệ: tối đa k người và không trùng nguồn lây -/
structure VaccinationPlan {n : ℕ} (inst : EpiNetInstance n) where
  W : Finset (Fin n)
  budget_ok : W.card ≤ inst.k
  disjoint_source : Disjoint W inst.I₀

/-- Trạng thái khởi tạo ở bước t = 0 -/
def initState {n : ℕ} (inst : EpiNetInstance n) (plan : VaccinationPlan inst) (v : Fin n) : SIRState :=
  if v ∈ plan.W then SIRState.R
  else if v ∈ inst.I₀ then SIRState.I
  else SIRState.S

end EpiNet
