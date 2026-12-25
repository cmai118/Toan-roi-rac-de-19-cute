# Chứng minh Toán học các Định lý T1–T6 (Dự án EpiNet — Đề tài 19)

Tài liệu này trình bày chứng minh chi tiết (bổ trợ cho Mục 4 của báo cáo) cho 6 kết quả lý thuyết cốt lõi của đề tài EpiNet.

---

## T1. Bậc trung bình kỳ vọng của mạng Erdős–Rényi $G(n, p)$ và Định lý bắt tay

### 1.1. Định lý bắt tay
Với mọi đồ thị vô hướng đơn $G = (V, E)$ hữu hạn:
$$\sum_{v \in V} \deg(v) = 2|E|.$$

**Chứng minh:** Mỗi cạnh $e = \{u, v\} \in E$ nối hai đỉnh phân biệt $u$ và $v$, do đó đóng góp $1$ vào $\deg(u)$ và $1$ vào $\deg(v)$ (tổng cộng đóng góp $2$ vào tổng bậc toàn đồ thị). Lấy tổng trên tất cả $|E|$ cạnh thu được $\sum_{v \in V} \deg(v) = 2|E|$. *(Định lý này đã được hình thức hóa không còn `sorry` trong `lean/EpinetLean/Theorems.lean` qua bổ đề `sum_degrees_eq_twice_card_edges` của Mathlib).*

### 1.2. Bậc trung bình kỳ vọng của $G(n, p)$
Trong mô hình đồ thị ngẫu nhiên $G(n, p)$ gồm $n$ đỉnh, mỗi cặp đỉnh phân biệt $\{u, v\}$ có cạnh nối độc lập với xác suất $p$.

**Chứng minh:** Xét một đỉnh $v$ cố định. Có $n - 1$ đỉnh khác có thể nối với $v$. Với mỗi đỉnh $u \neq v$, đặt biến ngẫu nhiên chỉ thị:
$$X_{vu} = \begin{cases} 1 & \text{nếu } \{v, u\} \in E, \\ 0 & \text{ngược lại.} \end{cases}$$
Khi đó $\mathbb{E}[X_{vu}] = P(\{v, u\} \in E) = p$. Bậc của đỉnh $v$ là $\deg(v) = \sum_{u \neq v} X_{vu}$. Áp dụng tính tuyến tính của kỳ vọng:
$$\mathbb{E}[\deg(v)] = \sum_{u \neq v} \mathbb{E}[X_{vu}] = (n - 1)p.$$

---

## T2. Tính đúng của thuật toán Tarjan tìm đỉnh cắt (Articulation Points)

Gọi $T$ là cây duyệt theo chiều sâu (DFS) của đồ thị vô hướng liên thông $G = (V, E)$. Với mỗi đỉnh $u$, đặt:
- $\text{disc}[u]$: thời điểm thăm $u$ lần đầu.
- $\text{low}[u]$: giá trị $\text{disc}$ nhỏ nhất có thể đạt được từ cây con gốc $u$ bằng cách đi qua tối đa một cạnh ngược (back-edge).

**Tính chất nền tảng:** Trong DFS trên đồ thị vô hướng, không tồn tại cạnh nối ngang (cross-edge) giữa hai nhánh cây con khác nhau; mọi cạnh ngoài cây đều là cạnh ngược nối một đỉnh với tổ tiên của nó trên $T$.

**Chứng minh tiêu chí đỉnh cắt:**
1. **Trường hợp $u$ là gốc của cây DFS:**
   - Nếu $u$ có ít nhất $2$ con $v_1, v_2$ trong $T$, vì không có cạnh nối ngang giữa hai cây con gốc $v_1$ và $v_2$, khi xóa $u$ thì không còn đường đi nào giữa $v_1$ và $v_2$. Do đó $u$ là đỉnh cắt.
   - Ngược lại, nếu $u$ chỉ có $1$ con $v$, việc xóa $u$ giữ nguyên cây con gốc $v$ liên thông nên $u$ không phải đỉnh cắt.
2. **Trường hợp $u$ không phải gốc:**
   - Đỉnh $u$ là đỉnh cắt khi và chỉ khi tồn tại một con $v$ của $u$ trong $T$ thỏa mãn $\text{low}[v] \ge \text{disc}[u]$.
   - *Chiều thuận ($\Rightarrow$):* Nếu $u$ là đỉnh cắt, việc xóa $u$ tách ít nhất một cây con gốc $v$ ra khỏi tổ tiên của $u$. Điều đó có nghĩa không đỉnh nào trong cây con gốc $v$ có cạnh ngược đi lên tổ tiên thực sự của $u$ (những đỉnh có $\text{disc} < \text{disc}[u]$), suy ra $\text{low}[v] \ge \text{disc}[u]$.
   - *Chiều đảo ($\Leftarrow$):* Nếu tồn tại con $v$ sao cho $\text{low}[v] \ge \text{disc}[u]$, thì mọi đường đi từ cây con gốc $v$ ra ngoài đều phải đi qua $u$ (không có đường tắt lên tổ tiên của $u$). Xóa $u$ làm $v$ mất liên thông với cha của $u$, nên $u$ là đỉnh cắt.

---

## T3. Tương đương giữa SIR ($\gamma = 1$) và bài toán thẩm thấu cạnh (Bond Percolation)

Xét mô hình SIR rời rạc trên đồ thị $G = (V, E)$ với xác suất lây $\beta$ và xác suất hồi phục trong đúng $1$ bước thời gian $\gamma = 1$, bắt đầu từ nguồn lây $I_0$.

**Phát biểu:** Tập hợp tất cả các đỉnh từng bị nhiễm trong quá trình lan truyền SIR có cùng phân phối xác suất với hợp các thành phần liên thông chứa $I_0$ trong đồ thị con ngẫu nhiên $G_\beta$ (thu được bằng cách giữ lại mỗi cạnh của $G$ độc lập với xác suất $\beta$).

**Chứng minh:**
- Vì $\gamma = 1$, mỗi đỉnh $u$ khi bị nhiễm tại thời điểm $t$ sẽ lây nhiễm cho từng hàng xóm khỏe $v$ của nó đúng một lần với xác suất $\beta$ (độc lập giữa các cạnh), rồi ngay lập tức chuyển sang trạng thái $R$ ở bước $t+1$ và không còn khả năng lây nữa.
- Do đó, ta có thể "tung đồng xu trước" cho mỗi cạnh $e = \{u, v\} \in E$ với xác suất mở cạnh là $\beta$ (độc lập nhau), tạo thành đồ thị con $G_\beta$.
- Một đỉnh $w$ bị nhiễm trong quá trình SIR khi và chỉ khi tồn tại một đường đi gồm toàn các cạnh mở từ một đỉnh $s \in I_0$ đến $w$ trong $G_\beta$.
- Vì vậy, tập các đỉnh từng bị nhiễm trùng khớp hoàn toàn về mặt phân phối với thành phần liên thông chứa $I_0$ trong $G_\beta$.

---

## T4. Tính đúng của cấu trúc dữ liệu Union-Find (DSU)

Cấu trúc Union-Find quản lý một phân hoạch các đỉnh thành các tập rời nhau bằng mảng `parent` (mỗi tập biểu diễn bởi một cây có gốc là đại diện của tập).

**Bất biến (Invariant):** Sau mọi chuỗi thao tác `union(u, v)` và `find(x)`, hai đỉnh $a, b$ có cùng gốc (`find(a) == find(b)`) khi và chỉ khi chúng liên thông với nhau qua các cạnh đã được thêm vào.

**Chứng minh bằng quy nạp theo số thao tác:**
- **Cơ sở:** Ban đầu chưa có cạnh nào, mỗi đỉnh tự là gốc của chính nó (`parent[x] = x`). Hai đỉnh cùng gốc khi và chỉ khi $a = b$, đúng với bất biến.
- **Bước quy nạp:**
  - *Thao tác `find(x)` (có nén đường — path compression):* Gán lại `parent[x]` trực tiếp vào gốc $r$ của cây chứa $x$. Thao tác này không làm thay đổi tập hợp đỉnh thuộc cùng một cây hay gốc của cây, nên bất biến vẫn giữ nguyên.
  - *Thao tác `union(u, v)`:* Tìm hai gốc $r_u = \text{find}(u)$ và $r_v = \text{find}(v)$. Nếu $r_u = r_v$ thì hai đỉnh đã cùng thành phần, không đổi gì. Nếu $r_u \neq r_v$, ta nối gốc $r_u$ vào $r_v$, hợp nhất hai cây thành một cây duy nhất có gốc là $r_v$. Khi đó mọi đỉnh thuộc hai thành phần cũ đều có chung gốc $r_v$, khớp với việc thêm cạnh $\{u, v\}$.
- **Độ phức tạp:** Khi kết hợp nén đường (path compression) và hợp theo hạng/kích thước (union by rank/size), chi phí trung bình (amortized) cho mỗi thao tác là $O(\alpha(n))$, với $\alpha$ là hàm nghịch đảo Ackermann tăng cực chậm (theo kết quả kinh điển của Tarjan, 1975).

---

## T5. SIR thời gian liên tục và thuật toán Gillespie

Trong mô hình SIR liên tục, mỗi cạnh hoạt động $S\text{–}I$ sinh sự kiện lây nhiễm theo quá trình Poisson tốc độ $\beta$, và mỗi đỉnh $I$ hồi phục theo quá trình Poisson tốc độ $\gamma$. Giả sử tại thời điểm hiện tại có $m_I$ đỉnh đang nhiễm và $m_{SI}$ cạnh nối giữa tập $S$ và tập $I$.

**Chứng minh:**
1. **Phân phối của thời gian chờ đến sự kiện tiếp theo:**
   Gọi $T_1, T_2, \dots, T_r$ là các biến ngẫu nhiên độc lập có phân phối mũ với tốc độ $\lambda_1, \dots, \lambda_r$ (trong đó tổng tốc độ là $\Lambda = \sum_{i=1}^r \lambda_i = \beta m_{SI} + \gamma m_I$). Với mọi $t \ge 0$:
   $$P(\min_i T_i > t) = \prod_{i=1}^r P(T_i > t) = \prod_{i=1}^r e^{-\lambda_i t} = e^{-\Lambda t}.$$
   Do đó thời gian chờ $\Delta t = \min_i T_i$ cũng tuân theo phân phối mũ $\text{Exp}(\Lambda)$.
2. **Xác suất chọn sự kiện:**
   Xác suất để sự kiện thứ $i$ xảy ra trước tất cả các sự kiện còn lại là $\frac{\lambda_i}{\Lambda}$. Nhờ tính chất không nhớ (memoryless) của phân phối mũ, sau khi thực hiện sự kiện và cập nhật lại trạng thái ($m_I, m_{SI}$), quá trình lặp lại hoàn toàn độc lập với quá khứ.
3. **Ước lượng số lần chạy Monte Carlo:**
   Theo bất đẳng thức Chebyshev / sai số chuẩn của trung bình mẫu, để sai số chuẩn của ước lượng nhỏ hơn $\varepsilon$ khi độ lệch chuẩn của mẫu là $\sigma$, ta chọn số lần chạy $m \ge \left(\frac{\sigma}{\varepsilon}\right)^2$.

---

## T6. Ngưỡng dịch $T_c$ và Phản ví dụ không dưới môđun (Non-submodularity)

### 6.1. Công thức ngưỡng dịch trên mạng cấu hình
Trong mô hình thẩm thấu cạnh với xác suất truyền $T$ trên mạng lớn không tương quan bậc, một đỉnh bị nhiễm (không phải nguồn) có bậc dư (excess degree) kỳ vọng bằng:
$$\langle k_{\text{excess}} \rangle = \frac{\sum_k k(k-1)P(k)}{\sum_k k P(k)} = \frac{\langle k^2 \rangle - \langle k \rangle}{\langle k \rangle}.$$
Dịch bùng phát thành thành phần khổng lồ khi số ca lây thứ cấp kỳ vọng $R_0 = T \cdot \langle k_{\text{excess}} \rangle > 1$. Do đó, ngưỡng dịch tới hạn là:
$$T_c = \frac{\langle k \rangle}{\langle k^2 \rangle - \langle k \rangle}.$$

### 6.2. Phản ví dụ chứng minh hàm mục tiêu tiêm chủng KHÔNG dưới môđun
Đặt $f(W)$ là số người kỳ vọng được cứu (không bị nhiễm) khi tiêm chủng cho tập đỉnh $W$. Nếu $f$ là hàm dưới môđun (submodular), với mọi $A \subseteq B$ và phần tử $x \notin B$ phải thỏa mãn tính lợi ích biên giảm dần:
$$f(A \cup \{x\}) - f(A) \ge f(B \cup \{x\}) - f(B).$$

**Phản ví dụ:** Xét đồ thị vòng tròn $4$ đỉnh `0 - 1 - 2 - 3 - 0`, nguồn lây duy nhất $I_0 = \{0\}$, và xác suất $\beta = 1, \gamma = 1$.
- Khi $W = \emptyset$: Dịch từ `0` lây sang `1` và `3`, sau đó lây sang `2`. Cả $4$ người đều nhiễm $\Rightarrow f(\emptyset) = 0$.
- Khi $W = \{1\}$ (tiêm đỉnh `1`): Dịch vẫn từ `0` đi sang `3` rồi lây sang `2`. Chỉ cứu được mình `1` $\Rightarrow f(\{1\}) = 1$.
- Khi $W = \{3\}$ (tiêm đỉnh `3`): Tương tự, dịch đi qua `1` sang `2`. Chỉ cứu được mình `3` $\Rightarrow f(\{3\}) = 1$.
- Khi $W = \{1, 3\}$ (tiêm cả `1` và `3`): Đỉnh `0` bị cô lập hoàn toàn, đỉnh `2` cũng được bảo vệ. Cứu được $3$ người (`1, 2, 3`) $\Rightarrow f(\{1, 3\}) = 3$.

So sánh lợi ích biên khi thêm đỉnh `3` vào $A = \emptyset$ và $B = \{1\}$:
- $f(A \cup \{3\}) - f(A) = f(\{3\}) - f(\emptyset) = 1 - 0 = 1$.
- $f(B \cup \{3\}) - f(B) = f(\{1, 3\}) - f(\{1\}) = 3 - 1 = 2$.

Vì $1 < 2$, hàm $f(W)$ vi phạm tính lợi ích biên giảm dần, do đó **không phải hàm dưới môđun**. (Điều này giải thích vì sao thuật toán tham lam không có bảo đảm xấp xỉ $1 - 1/e$ kinh điển, nhưng vẫn hữu ích trong thực nghiệm làm heuristic so sánh).