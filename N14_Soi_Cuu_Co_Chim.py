import mesa
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
# 1. CẤU HÌNH MÔ HÌNH
RONG, CAO = 20, 20

SO_CUU = 90
SO_SOI = 12
SO_CHIM = 30

THOI_GIAN_MOC_CO = 15

# Năng lượng khi ăn thức ăn.
NANG_LUONG_CO = 5.0
NANG_LUONG_NHAN_KHI_AN_CUU = 20.0

# Năng lượng khởi tạo của từng loài.
NANG_LUONG_BD_CUU = 6.0
NANG_LUONG_BD_SOI = 14.0

# Ngưỡng và xác suất sinh sản riêng cho từng loài.
NANG_LUONG_SINH_SAN_CUU = 8.0
NANG_LUONG_SINH_SAN_SOI = 16.0

TY_LE_SINH_CUU = 0.06
TY_LE_SINH_SOI = 0.025

# Phạm vi tìm kiếm thức ăn.
TAM_NHIN_CUU = 3
TAM_NHIN_SOI = 5

# Phạm vi tương tác và tốc độ đàn chim.
BAN_KINH_CHIM = 2.5
TOC_DO_CHIM_MIN = 0.35
TOC_DO_CHIM_MAX = 0.85

# Xác suất Sói bắt được Cừu.
TY_LE_BAT_CO_BAN = 0.90   # ty lệ bắt cơ bản khi không có chim 
TY_LE_BAT_CO_CHIM = 0.55 # xác suất bắt khi có chim

SEED = 42

# 2. HÀM HỖ TRỢ TÍNH TOÁN

def vector_torus(pos1, pos2, width=RONG, height=CAO):
    """
    Tính vector ngắn nhất từ pos1 đến pos2 trên không gian vòng.
    Ví dụ:
    - pos1 ở x = 19
    - pos2 ở x = 1
    Hai vị trí thực tế chỉ cách nhau 2 ô,
    không phải 18 ô vì bản đồ có thể nối hai biên.
    """
    dx = pos2[0] - pos1[0]
    dy = pos2[1] - pos1[1]

    if dx > width / 2:
        dx -= width
    elif dx < -width / 2:
        dx += width

    if dy > height / 2:
        dy -= height
    elif dy < -height / 2:
        dy += height
    return np.array([dx, dy], dtype=float)

def kc_binh_phuong(pos1, pos2):
    """Tính bình phương khoảng cách trên lưới vòng."""
    v = vector_torus(pos1, pos2)
    return np.dot(v, v)

# 3. LỚP CỎ

class OCo(mesa.Agent):

    def __init__(self, model):
        super().__init__(model)

        self.da_moc = True
        self.dem_moc = 0

    def bi_an(self):
        """Cỏ bị ăn và bắt đầu đếm thời gian mọc lại."""
        if self.da_moc:
            self.da_moc = False
            self.dem_moc = THOI_GIAN_MOC_CO

    def moc_nhanh_hon(self):
        """Chim giúp cỏ rút ngắn một đơn vị thời gian mọc.Nếu bộ đếm về 0 thì cỏ mọc lại ngay."""
        if not self.da_moc and self.dem_moc > 0:
            self.dem_moc -= 1
            self.model.co_chim_giup += 1
            if self.dem_moc <= 0:
                self.da_moc = True
                self.dem_moc = 0
    def step(self):
        """Cỏ tự mọc lại sau thời gian quy định."""
        if not self.da_moc:
            self.dem_moc -= 1
            if self.dem_moc <= 0:
                self.da_moc = True
                self.dem_moc = 0

# 4. LỚP ĐỘNG VẬT CHUNG
class DongVat(mesa.Agent):

    def __init__(self, model, nang_luong):
        super().__init__(model)

        self.nang_luong = nang_luong

    def di_ve_phia(self, muc_tieu):
        """Di chuyển một ô về phía mục tiêu.
        - Không trừ năng lượng khi di chuyển.
        - Nếu không có mục tiêu thì di chuyển ngẫu nhiên.
        - Nếu đã đứng tại mục tiêu thì giữ nguyên vị trí.
        """
        if self.pos is None:
            return

        if muc_tieu == self.pos:
            return

        cac_o_ke = list(
            self.model.grid.get_neighborhood(
                self.pos,
                moore=False,
                include_center=False
            )
        )

        if not cac_o_ke:
            return

        if muc_tieu is None:
            # Không tìm thấy thức ăn thì di chuyển ngẫu nhiên.
            o_moi = self.model.random.choice(cac_o_ke)
        else:
            # Xáo trộn để tránh thiên lệch hướng khi khoảng cách bằng nhau.
            self.model.random.shuffle(cac_o_ke)
            # Chọn ô gần mục tiêu nhất.
            o_moi = min(
                cac_o_ke,
                key=lambda o: kc_binh_phuong(o, muc_tieu)
            )
        self.model.grid.move_agent(self, o_moi)

    def tieu_hao_nang_luong(self):
        """Mỗi lượt động vật mất 1 năng lượng,
        kể cả khi đứng yên hoặc không tìm thấy thức ăn.
        """
        if self.pos is None:
            return
        self.nang_luong -= 1.0
        if self.nang_luong <= 0:
            self.chet()
    def chet(self):
        """Xóa động vật khỏi lưới và mô hình."""
        if self.pos is not None:
            self.model.grid.remove_agent(self)
        self.remove()

# 5. LỚP CỪU

class Cuu(DongVat):

    def tim_co_xanh(self):
        """Tìm ô có cỏ xanh trong phạm vi nhìn thấy."""
        cac_o = self.model.grid.get_neighborhood(
            self.pos,
            moore=True,
            include_center=True,
            radius=self.model.tam_nhin_cuu
        )
        o_co = [
            o for o in cac_o
            if any(
                isinstance(t, OCo) and t.da_moc
                for t in self.model.grid.get_cell_list_contents([o])
            )
        ]

        if not o_co:
            return None
        # Chọn ô cỏ gần Cừu nhất.
        return min(
            o_co,
            key=lambda o: kc_binh_phuong(self.pos, o)
        )
    def an_co_tai_cho(self):
        """Cừu ăn cỏ tại ô hiện tại nếu có cỏ xanh."""
        if self.pos is None:
            return False
        for tn in self.model.grid.get_cell_list_contents([self.pos]):
            if isinstance(tn, OCo) and tn.da_moc:
                tn.bi_an()
                self.nang_luong += NANG_LUONG_CO
                self.model.cuu_an_co += 1
                return True
        return False
    def step(self):
        if self.pos is None:
            return
        self.model.luot_cuu += 1
        # Bước 1: Ưu tiên ăn cỏ ngay tại ô đang đứng.
        da_an = self.an_co_tai_cho()
        if not da_an:
            # Bước 2: Nếu không có cỏ thì tìm cỏ gần nhất.
            muc_tieu = self.tim_co_xanh()
            # Bước 3: Di chuyển về phía cỏ.
            self.di_ve_phia(muc_tieu)
            if self.pos is None:
                return
            # Bước 4: Kiểm tra và ăn cỏ tại ô vừa di chuyển đến.
            self.an_co_tai_cho()
        # Bước 5: Mỗi lượt mất 1 năng lượng.
        self.tieu_hao_nang_luong()
        if self.pos is None:
            return
        # Bước 6: Kiểm tra điều kiện sinh sản.
        if (
            self.nang_luong >= NANG_LUONG_SINH_SAN_CUU
            and self.model.random.random() < TY_LE_SINH_CUU
        ):
            # Chia đôi năng lượng cho Cừu bố/mẹ và Cừu con.
            self.nang_luong /= 2.0
            # Cừu con được tạo tại cùng ô với Cừu bố/mẹ.
            cuu_con = Cuu(
                self.model,
                self.nang_luong
            )
            self.model.grid.place_agent(
                cuu_con,
                self.pos
            )
# 6. LỚP SÓI

class Soi(DongVat):
    def tim_cuu(self):
        """Tìm ô có Cừu gần nhất trong phạm vi nhìn thấy."""
        cac_o = self.model.grid.get_neighborhood(
            self.pos,
            moore=True,
            include_center=True,
            radius=self.model.tam_nhin_soi
        )
        o_cuu = [
            o for o in cac_o
            if any(
                isinstance(t, Cuu)
                for t in self.model.grid.get_cell_list_contents([o])
            )
        ]
        if not o_cuu:
            return None
        # Chọn ô có Cừu gần nhất.
        return min(
            o_cuu,
            key=lambda o: kc_binh_phuong(self.pos, o)
        )
    def step(self):
        if self.pos is None:
            return
        self.model.luot_soi += 1
        # Bước 1: Tìm Cừu gần nhất.
        muc_tieu = self.tim_cuu()
        # Bước 2: Di chuyển về phía Cừu.
        # Nếu đã cùng ô với Cừu thì Sói đứng lại.
        self.di_ve_phia(muc_tieu)
        if self.pos is None:
            return
        # Bước 3: Kiểm tra Cừu tại ô hiện tại.
        cuu_tai_o = [
            t for t in self.model.grid.get_cell_list_contents([self.pos])
            if isinstance(t, Cuu)
        ]
        if cuu_tai_o:
            # Kiểm tra có chim ở gần Sói hay không.
            co_chim = self.model.co_chim_gan(self.pos)
            self.model.soi_gap_cuu += 1
            if co_chim:
                self.model.soi_gap_co_chim += 1
            # Nếu có chim thì xác suất bắt Cừu giảm xuống.
            if co_chim:
                ty_le_bat = TY_LE_BAT_CO_CHIM
            else:
                ty_le_bat = TY_LE_BAT_CO_BAN
            # Bước 4: Thử bắt Cừu theo xác suất.
            if self.model.random.random() < ty_le_bat:
                # Chọn ngẫu nhiên một Cừu tại ô hiện tại.
                cuu_bi_bat = self.model.random.choice(cuu_tai_o)
                # Xóa Cừu khỏi mô hình.
                cuu_bi_bat.chet()
                # Sói nhận năng lượng khi ăn Cừu.
                self.nang_luong += NANG_LUONG_NHAN_KHI_AN_CUU
                self.model.soi_an_cuu += 1
                if co_chim:
                    self.model.soi_an_co_chim += 1
        # Bước 5: Mỗi lượt Sói mất 1 năng lượng.
        self.tieu_hao_nang_luong()
        if self.pos is None:
            return
        # Bước 6: Kiểm tra điều kiện sinh sản.
        if (
            self.nang_luong >= NANG_LUONG_SINH_SAN_SOI
            and self.model.random.random() < TY_LE_SINH_SOI
        ):
            # Chia đôi năng lượng cho Sói bố/mẹ và Sói con.
            self.nang_luong /= 2.0

            soi_con = Soi(
                self.model,
                self.nang_luong
            )
            self.model.grid.place_agent(
                soi_con,
                self.pos
            )
# 7. LỚP CHIM BOIDS

class ChimBoid(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        # Vận tốc ban đầu ngẫu nhiên (kèm biến tạm phục vụ cập nhật 2 pha).
        self.van_toc = np.array([
            model.random.uniform(-1, 1),
            model.random.uniform(-1, 1)
        ], dtype=float)
        do_lon = np.linalg.norm(self.van_toc)
        if do_lon > 0:
            self.van_toc = self.van_toc / do_lon * 0.5
        else:
            self.van_toc = np.array([0.5, 0.0], dtype=float)
        self.van_toc_moi = self.van_toc.copy()
    def tinh_van_toc(self):
        """
        Tính vận tốc mới dựa trên ba quy tắc Boids:
        1. Cohesion: Bay về phía trung tâm đàn.
        2. Alignment: Bay cùng hướng với đàn.
        3. Separation: Giữ khoảng cách với chim khác.
        """
        if self.pos is None:
            return self.van_toc
        hang_xom = self.model.space.get_neighbors(
            self.pos,
            radius=BAN_KINH_CHIM,
            include_center=False
        )
        if len(hang_xom) == 0:
            return self.van_toc
        # QUY TẮC 1: COHESION
        # Hướng về trung tâm đàn chim.
        # Tính vector ngắn nhất từ chim hiện tại đến từng chim hàng xóm.
        # Cách này xử lý đúng khi đàn chim nằm ở hai phía biên bản đồ.
        cac_vector = [
            vector_torus(self.pos, chim.pos)
            for chim in hang_xom
            if chim.pos is not None
        ]
        if cac_vector:
            luc_hut = np.mean(cac_vector, axis=0)
        else:
            luc_hut = np.zeros(2)
        # QUY TẮC 2: ALIGNMENT
        # Điều chỉnh hướng bay theo đàn.
        cac_van_toc = [
            chim.van_toc
            for chim in hang_xom
            if chim.pos is not None
        ]
        if cac_van_toc:
            van_toc_tb = np.mean(cac_van_toc, axis=0)

            luc_dong_huong = van_toc_tb - self.van_toc

        else:
            luc_dong_huong = np.zeros(2)
        # QUY TẮC 3: SEPARATION
        # Tránh va chạm với chim khác.
        luc_tach = np.zeros(2)

        for chim in hang_xom:

            if chim.pos is None:
                continue

            # Vector hướng từ chim hàng xóm đến chim hiện tại.
            vector = vector_torus(chim.pos, self.pos)

            khoang_cach = np.linalg.norm(vector)

            # Nếu quá gần thì tăng lực đẩy.
            if 0 < khoang_cach < 1.5:
                luc_tach += vector / khoang_cach

       
        # KẾT HỢP BA QUY TẮC
       

        van_toc_moi = (
            self.van_toc
            + 0.03 * luc_hut
            + 0.08 * luc_dong_huong
            + 0.15 * luc_tach
        )

        return van_toc_moi

    def tranh_soi(self):
        """Chim tránh xa khu vực có Sói."""

        if self.pos is None:
            return np.zeros(2)

        # Xác định ô lưới chứa chim.
        o_hien_tai = (
            int(self.pos[0]) % RONG,
            int(self.pos[1]) % CAO
        )

        # Tìm Sói trong phạm vi 2 ô.
        cac_o = self.model.grid.get_neighborhood(
            o_hien_tai,
            moore=True,
            include_center=True,
            radius=2
        )

        luc_tranh = np.zeros(2)

        for o in cac_o:

            cac_agent = self.model.grid.get_cell_list_contents([o])

            for agent in cac_agent:

                if isinstance(agent, Soi):

                    # Vector hướng từ vị trí Sói đến vị trí chim.
                    luc_tranh += vector_torus(
                        o,
                        o_hien_tai
                    )

        return luc_tranh

    def huong_co(self):
        """
        Chim có xu hướng bay về khu vực có cỏ xanh.
        Tính hướng trung bình đến các ô cỏ xanh gần đó,
        thay vì chỉ chọn ô cỏ đầu tiên tìm thấy.
        """

        if self.pos is None:
            return np.zeros(2)

        o_hien_tai = (
            int(self.pos[0]) % RONG,
            int(self.pos[1]) % CAO
        )

        # Tìm các ô xung quanh chim.
        cac_o = self.model.grid.get_neighborhood(
            o_hien_tai,
            moore=True,
            include_center=True,
            radius=2
        )
        cac_vector = []
        for o in cac_o:
            cac_agent = self.model.grid.get_cell_list_contents([o])
            # Nếu ô có cỏ xanh thì lấy vector hướng đến ô đó.
            co_xanh = any(
                isinstance(agent, OCo) and agent.da_moc
                for agent in cac_agent
            )
            if co_xanh:
                cac_vector.append(
                    vector_torus(o_hien_tai, o)
                )
        if not cac_vector:
            return np.zeros(2)
        return np.mean(cac_vector, axis=0)
    def tinh_van_toc_moi(self):
        """Pha 1: Tính vận tốc mới cho chim (kẹp tốc độ trong [0.35, 0.85])."""
        if self.pos is None:
            return
        van_toc_moi = self.tinh_van_toc()
        van_toc_moi += 0.25 * self.tranh_soi()
        van_toc_moi += 0.03 * self.huong_co()
        do_lon = np.linalg.norm(van_toc_moi)
        if do_lon == 0:
            self.van_toc_moi = np.array([TOC_DO_CHIM_MIN, 0.0], dtype=float)
        elif do_lon > TOC_DO_CHIM_MAX:
            self.van_toc_moi = (van_toc_moi / do_lon) * TOC_DO_CHIM_MAX
        elif do_lon < TOC_DO_CHIM_MIN:
            self.van_toc_moi = (van_toc_moi / do_lon) * TOC_DO_CHIM_MIN
        else:
            self.van_toc_moi = van_toc_moi

    def di_chuyen(self):
        """Pha 2: Áp dụng vận tốc mới, di chuyển và giúp cỏ mọc nhanh hơn."""
        if self.pos is None:
            return
        self.van_toc = self.van_toc_moi
        vi_tri_moi = np.array(self.pos) + self.van_toc
        # Không gian vòng: vượt biên thì xuất hiện ở phía đối diện.
        vi_tri_moi[0] %= RONG
        vi_tri_moi[1] %= CAO
        self.model.space.move_agent(
            self,
            vi_tri_moi
        )
        # Chim giúp cỏ tại ô nó vừa bay đến mọc nhanh hơn.
        o_chim = (
            int(self.pos[0]) % RONG,
            int(self.pos[1]) % CAO
        )
        for agent in self.model.grid.get_cell_list_contents([o_chim]):
            if isinstance(agent, OCo):
                agent.moc_nhanh_hon()
                break
# 8. LỚP MÔ HÌNH HỆ SINH THÁI
# ============================================================

class HeSinhThai(mesa.Model):

    def __init__(
        self,
        so_cuu=SO_CUU,
        so_soi=SO_SOI,
        so_chim=SO_CHIM,
        tam_nhin_cuu=TAM_NHIN_CUU,
        tam_nhin_soi=TAM_NHIN_SOI,
        seed=SEED
    ):

        super().__init__(rng=seed)

       
        # TẠO KHÔNG GIAN MÔ PHỎNG
       

        # Lưới rời rạc cho Cỏ, Cừu và Sói.
        self.grid = mesa.space.MultiGrid(
            RONG,
            CAO,
            torus=True
        )

        # Không gian liên tục cho Chim Boids.
        self.space = mesa.space.ContinuousSpace(
            RONG,
            CAO,
            torus=True
        )

        self.tam_nhin_cuu = tam_nhin_cuu
        self.tam_nhin_soi = tam_nhin_soi

        self.thoi_gian = 0

       
        # CÁC BIẾN THỐNG KÊ
       

        self.luot_cuu = 0
        self.luot_soi = 0

        self.cuu_an_co = 0
        self.soi_an_cuu = 0

        self.soi_gap_cuu = 0
        self.soi_gap_co_chim = 0
        self.soi_an_co_chim = 0

        self.co_chim_giup = 0

       
        # KHỞI TẠO CỎ
       

        # Mỗi ô trên lưới có một đối tượng cỏ (50% mọc xanh ban đầu, 50% đang chờ mọc).
        for x in range(RONG):
            for y in range(CAO):
                co = OCo(self)
                if self.random.random() >= 0.5:
                    co.da_moc = False
                    co.dem_moc = self.random.randint(1, THOI_GIAN_MOC_CO)
                self.grid.place_agent(
                    co,
                    (x, y)
                )
        # KHỞI TẠO CỪU
        for _ in range(so_cuu):
            cuu = Cuu(
                self,
                NANG_LUONG_BD_CUU
            )
            vi_tri = (
                self.random.randrange(RONG),
                self.random.randrange(CAO)
            )
            self.grid.place_agent(
                cuu,
                vi_tri
            )       
        # KHỞI TẠO SÓI
        for _ in range(so_soi):
            soi = Soi(
                self,
                NANG_LUONG_BD_SOI
            )
            vi_tri = (
                self.random.randrange(RONG),
                self.random.randrange(CAO)
            )

            self.grid.place_agent(
                soi,
                vi_tri
            )

       
        # KHỞI TẠO CHIM
       

        for _ in range(so_chim):

            chim = ChimBoid(self)

            vi_tri = (
                self.random.uniform(0, RONG),
                self.random.uniform(0, CAO)
            )

            self.space.place_agent(
                chim,
                vi_tri
            )

       
        # LƯU LỊCH SỬ SỐ LƯỢNG SINH VẬT BẰNG MESA DATACOLLECTOR
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Cỏ xanh": lambda m: m.dem_co_xanh(),
                "Cừu": lambda m: m.dem_cuu(),
                "Sói": lambda m: m.dem_soi(),
                "Chim": lambda m: m.dem_chim(),
            }
        )
        self.datacollector.collect(self)

    def co_chim_gan(self, pos):
        """Kiểm tra có chim gần ô đang xét hay không."""

        if pos is None or ChimBoid not in self.agents_by_type:
            return False

        for chim in self.agents_by_type[ChimBoid]:

            if chim.pos is None:
                continue

            vi_tri_chim = (
                int(chim.pos[0]) % RONG,
                int(chim.pos[1]) % CAO
            )

            # Nếu khoảng cách bình phương <= 2 thì được coi là gần.
            if kc_binh_phuong(pos, vi_tri_chim) <= 2.0:
                return True

        return False

    def dem_co_xanh(self):
        """Đếm số ô cỏ đang mọc."""

        return sum(
            1
            for co in self.agents_by_type.get(OCo, [])
            if co.da_moc
        )

    def dem_cuu(self):
        """Đếm tổng số Cừu còn sống."""

        return len(self.agents_by_type.get(Cuu, []))

    def dem_soi(self):
        """Đếm tổng số Sói còn sống."""

        return len(self.agents_by_type.get(Soi, []))

    def dem_chim(self):
        """Đếm tổng số Chim."""

        return len(self.agents_by_type.get(ChimBoid, []))

    def step(self):
        """Chạy một bước mô phỏng."""

        self.thoi_gian += 1

        # Bước 1: Cỏ cập nhật thời gian mọc.
        self.agents_by_type[OCo].do("step")

        # Bước 2: Chim cập nhật đồng bộ 2 pha (tính vận tốc -> di chuyển).
        if ChimBoid in self.agents_by_type:
            self.agents_by_type[ChimBoid].do("tinh_van_toc_moi")
            self.agents_by_type[ChimBoid].do("di_chuyen")

        # Bước 3: Cừu tìm kiếm và ăn cỏ.
        if Cuu in self.agents_by_type:
            self.agents_by_type[Cuu].shuffle_do("step")

        # Bước 4: Sói tìm kiếm và săn Cừu.
        if Soi in self.agents_by_type:
            self.agents_by_type[Soi].shuffle_do("step")

        # Bước 5: Thu thập số liệu sau mỗi bước bằng DataCollector.
        self.datacollector.collect(self)


# ============================================================
# 9. GIAO DIỆN MÔ PHỎNG (BẢN NÂNG CẤP HIỆN ĐẠI)
# ============================================================

class GiaoDien:
    def __init__(self):
        self.model = HeSinhThai()
        self.dang_chay = False
        self.khoang_nghi = 250

        # Nền xám trắng dịu mắt thay vì trắng gắt
        self.fig = plt.figure(figsize=(15.5, 8.5), facecolor="#F4F6F9")
        self.fig.suptitle(
            "MÔ PHỎNG HỆ SINH THÁI: CỎ - CỪU - SÓI - CHIM BOIDS",
            fontsize=16,
            fontweight="bold",
            color="#1F2937",
            y=0.96
        )

        # Bố cục 2 cột thoáng đãng
        self.ax_map = self.fig.add_axes([0.04, 0.14, 0.44, 0.75])
        self.ax_chart = self.fig.add_axes([0.54, 0.54, 0.42, 0.35])

        # Chỉ dùng cmap cho nền đất (0) và cỏ xanh (1)
        self.cmap_nen = ListedColormap(["#E6D5B8", "#7BC96F"])

        # Nút điều khiển có màu sắc phân biệt
        self.ax_run = self.fig.add_axes([0.54, 0.44, 0.125, 0.048])
        self.ax_step = self.fig.add_axes([0.685, 0.44, 0.125, 0.048])
        self.ax_reset = self.fig.add_axes([0.83, 0.44, 0.13, 0.048])

        self.btn_run = Button(self.ax_run, "Run / Pause", color="#D1FAE5", hovercolor="#A7F3D0")
        self.btn_step = Button(self.ax_step, "Step (+1)", color="#DBEAFE", hovercolor="#BFDBFE")
        self.btn_reset = Button(self.ax_reset, "Reset", color="#FEE2E2", hovercolor="#FECACA")

        for btn in (self.btn_run, self.btn_step, self.btn_reset):
            btn.label.set_fontweight("bold")
            btn.label.set_color("#1F2937")

        self.btn_run.on_clicked(self.doi_trang_thai)
        self.btn_step.on_clicked(self.chay_mot_buoc)
        self.btn_reset.on_clicked(self.dat_lai)

        # Các thanh trượt điều chỉnh tham số (đặt gọn phía trên bảng thống kê)
        self.slider_speed = Slider(self.fig.add_axes([0.64, 0.390, 0.28, 0.020], facecolor="#E5E7EB"), "Tốc độ (ms) ", 50, 1000, valinit=250, valstep=50, color="#3B82F6")
        self.slider_cuu = Slider(self.fig.add_axes([0.64, 0.358, 0.28, 0.020], facecolor="#E5E7EB"), "Số Cừu      ", 20, 200, valinit=SO_CUU, valstep=5, color="#F59E0B")
        self.slider_soi = Slider(self.fig.add_axes([0.64, 0.326, 0.28, 0.020], facecolor="#E5E7EB"), "Số Sói      ", 2, 50, valinit=SO_SOI, valstep=1, color="#DC2626")
        self.slider_chim = Slider(self.fig.add_axes([0.64, 0.294, 0.28, 0.020], facecolor="#E5E7EB"), "Số Chim     ", 0, 80, valinit=SO_CHIM, valstep=5, color="#2563EB")
        self.slider_nhin_soi = Slider(self.fig.add_axes([0.64, 0.262, 0.28, 0.020], facecolor="#E5E7EB"), "Tầm nhìn Sói", 1, 8, valinit=TAM_NHIN_SOI, valstep=1, color="#6B7280")
        self.slider_nhin_cuu = Slider(self.fig.add_axes([0.64, 0.230, 0.28, 0.020], facecolor="#E5E7EB"), "Tầm nhìn Cừu", 1, 6, valinit=TAM_NHIN_CUU, valstep=1, color="#10B981")

        for sl in (self.slider_speed, self.slider_cuu, self.slider_soi, self.slider_chim, self.slider_nhin_soi, self.slider_nhin_cuu):
            sl.label.set_fontweight("bold")

        self.slider_speed.on_changed(self.doi_toc_do)
        self.slider_nhin_soi.on_changed(self.doi_tam_nhin_soi)
        self.slider_nhin_cuu.on_changed(self.doi_tam_nhin_cuu)

        # Khung thẻ thống kê (Info Card) gọn 2 cột, dùng Consolas để hiển thị đủ dấu tiếng Việt
        self.text_thong_ke = self.fig.text(
            0.54,
            0.03,
            "",
            fontsize=9.5,
            fontfamily=["Consolas", "Courier New", "monospace"],
            color="#111827",
            verticalalignment="bottom",
            bbox=dict(
                boxstyle="round,pad=0.7",
                facecolor="#FFFFFF",
                edgecolor="#D1D5DB",
                linewidth=1.2
            )
        )

        self.animation = FuncAnimation(
            self.fig,
            self.cap_nhat,
            interval=self.khoang_nghi,
            cache_frame_data=False
        )

        self.ve_lai()

    def tao_nen_co(self):
        """Tạo ma trận nền: 0 = Đất trống, 1 = Cỏ xanh."""
        nen = np.zeros((CAO, RONG), dtype=int)
        for agent in self.model.agents_by_type[OCo]:
            if agent.pos is not None and agent.da_moc:
                x, y = agent.pos
                nen[y, x] = 1
        return nen

    def ve_ban_do(self):
        """Vẽ nền cỏ và các sinh vật bằng ký hiệu nổi sắc nét."""
        self.ax_map.clear()

        # 1. Vẽ nền cỏ / đất trống
        self.ax_map.imshow(
            self.tao_nen_co(),
            cmap=self.cmap_nen,
            vmin=0,
            vmax=1,
            origin="lower"
        )

        # 2. Vẽ Cừu (chấm tròn trắng viền nâu đậm)
        cuu_x = [a.pos[0] for a in self.model.agents_by_type.get(Cuu, []) if a.pos is not None]
        cuu_y = [a.pos[1] for a in self.model.agents_by_type.get(Cuu, []) if a.pos is not None]
        self.ax_map.scatter(
            cuu_x, cuu_y,
            c="#FFFFFF", edgecolors="#92400E",
            marker="o", s=95, linewidths=1.3, zorder=3
        )

        # 3. Vẽ Sói (hình thoi đỏ đậm viền đen)
        soi_x = [a.pos[0] for a in self.model.agents_by_type.get(Soi, []) if a.pos is not None]
        soi_y = [a.pos[1] for a in self.model.agents_by_type.get(Soi, []) if a.pos is not None]
        self.ax_map.scatter(
            soi_x, soi_y,
            c="#DC2626", edgecolors="#111827",
            marker="D", s=110, linewidths=1.2, zorder=4
        )

        # 4. Vẽ Chim (tam giác xanh dương viền trắng)
        chim_x = [c.pos[0] for c in self.model.agents_by_type.get(ChimBoid, []) if c.pos is not None]
        chim_y = [c.pos[1] for c in self.model.agents_by_type.get(ChimBoid, []) if c.pos is not None]
        self.ax_map.scatter(
            chim_x, chim_y,
            c="#2563EB", edgecolors="#FFFFFF",
            marker="^", s=70, linewidths=0.7, zorder=5
        )

        # Lưới mờ phân tách từng ô đất
        self.ax_map.set_xlim(-0.5, RONG - 0.5)
        self.ax_map.set_ylim(-0.5, CAO - 0.5)
        self.ax_map.set_xticks(np.arange(-0.5, RONG, 1), minor=True)
        self.ax_map.set_yticks(np.arange(-0.5, CAO, 1), minor=True)
        self.ax_map.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.45)
        self.ax_map.set_xticks(range(0, RONG, 2))
        self.ax_map.set_yticks(range(0, CAO, 2))
        self.ax_map.tick_params(which="minor", bottom=False, left=False)

        # Chú giải đồng bộ ký hiệu
        self.ax_map.legend(
            handles=[
                Patch(facecolor="#7BC96F", edgecolor="#4D7C0F", label="Cỏ xanh"),
                Patch(facecolor="#E6D5B8", edgecolor="#A16207", label="Đất trống"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#92400E", markersize=8, label="Cừu"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#DC2626", markeredgecolor="#111827", markersize=7, label="Sói"),
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#2563EB", markersize=8, label="Chim")
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.06),
            ncol=5,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#D1D5DB",
            fontsize=9
        )

        self.ax_map.set_title(
            f"Bản đồ hệ sinh thái — Bước {self.model.thoi_gian}",
            fontsize=12, fontweight="bold", color="#1F2937", pad=10
        )

    def ve_bieu_do(self):
        """Vẽ biểu đồ đường đồng bộ màu sắc."""
        self.ax_chart.clear()
        self.ax_chart.set_facecolor("#FFFFFF")

        df = self.model.datacollector.get_model_vars_dataframe()
        mau_duong = {
            "Cỏ xanh": "#22C55E",
            "Cừu": "#F59E0B",
            "Sói": "#DC2626",
            "Chim": "#2563EB"
        }

        for ten in ("Cỏ xanh", "Cừu", "Sói", "Chim"):
            self.ax_chart.plot(
                df.index,
                df[ten],
                label=ten,
                color=mau_duong[ten],
                linewidth=2.2
            )

        self.ax_chart.set_title(
            "Biến động số lượng sinh vật",
            fontsize=12, fontweight="bold", color="#1F2937", pad=10
        )
        self.ax_chart.set_xlabel("Bước mô phỏng", fontsize=10, color="#374151")
        self.ax_chart.set_ylabel("Số lượng", fontsize=10, color="#374151")
        self.ax_chart.grid(True, linestyle="--", alpha=0.4)
        self.ax_chart.spines["top"].set_visible(False)
        self.ax_chart.spines["right"].set_visible(False)
        self.ax_chart.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    def ve_thong_ke(self):
        """Cập nhật bảng thống kê 2 cột gọn gàng."""
        ty_le_an_co = (self.model.cuu_an_co / self.model.luot_cuu * 100) if self.model.luot_cuu else 0.0
        xs_bat = (self.model.soi_an_cuu / self.model.soi_gap_cuu * 100) if self.model.soi_gap_cuu else 0.0
        xs_bat_chim = (self.model.soi_an_co_chim / self.model.soi_gap_co_chim * 100) if self.model.soi_gap_co_chim else 0.0
        gap_ko = self.model.soi_gap_cuu - self.model.soi_gap_co_chim
        an_ko = self.model.soi_an_cuu - self.model.soi_an_co_chim
        xs_bat_ko = (an_ko / gap_ko * 100) if gap_ko else 0.0

        thong_tin = (
            f"Bước hiện tại : {self.model.thoi_gian:<6} | Cừu ăn cỏ       : {self.model.cuu_an_co:<5}\n"
            f"Cỏ xanh       : {self.model.dem_co_xanh():<6} | Sói bắt Cừu     : {self.model.soi_an_cuu:<5}\n"
            f"Số lượng Cừu  : {self.model.dem_cuu():<6} | Chim giúp cỏ    : {self.model.co_chim_giup:<5}\n"
            f"Số lượng Sói  : {self.model.dem_soi():<6} | Tỷ lệ ăn cỏ/lượt: {ty_le_an_co:5.1f}%\n"
            f"Số lượng Chim : {self.model.dem_chim():<6} | XS bắt khi gặp  : {xs_bat:5.1f}%\n"
            f"Có Chim báo   : {xs_bat_chim:5.1f}% | Không có Chim   : {xs_bat_ko:5.1f}%"
        )
        self.text_thong_ke.set_text(thong_tin)

    def ve_lai(self):
        self.ve_ban_do()
        self.ve_bieu_do()
        self.ve_thong_ke()
        self.fig.canvas.draw_idle()

    def cap_nhat(self, frame):
        if self.dang_chay:
            self.model.step()
            self.ve_lai()

    def doi_trang_thai(self, event):
        self.dang_chay = not self.dang_chay

    def chay_mot_buoc(self, event):
        self.dang_chay = False
        self.model.step()
        self.ve_lai()

    def dat_lai(self, event):
        self.dang_chay = False
        self.model = HeSinhThai(
            so_cuu=int(self.slider_cuu.val),
            so_soi=int(self.slider_soi.val),
            so_chim=int(self.slider_chim.val),
            tam_nhin_cuu=int(self.slider_nhin_cuu.val),
            tam_nhin_soi=int(self.slider_nhin_soi.val),
        )
        self.ve_lai()

    def doi_tam_nhin_soi(self, value):
        self.model.tam_nhin_soi = int(value)

    def doi_tam_nhin_cuu(self, value):
        self.model.tam_nhin_cuu = int(value)

    def doi_toc_do(self, value):
        self.khoang_nghi = int(value)
        self.animation.event_source.interval = self.khoang_nghi
        if self.dang_chay:
            self.animation.event_source.stop()
            self.animation.event_source.start()

    def hien_thi(self):
        plt.show()
# ============================================================
# 10. CHẠY CHƯƠNG TRÌNH
# ============================================================

if __name__ == "__main__":
    giao_dien = GiaoDien()
    giao_dien.hien_thi()