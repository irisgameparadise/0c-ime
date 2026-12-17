# qsel: the selection model without onnxruntime (README.md); 桌面另跑 fp32 選字與補標點。
#
#   make test                      size arithmetic (qsel_sizes_test.c), binary16 decode vs qsel_f16_ref.py, E4B11 decode vs qsel_e4_ref.py, then library + tests on a random small model (numpy)
#   make test-f16                  binary16 → binary32 only (plain C, plus F16C on x86-64). The NEON body is not run here.
#   make test-e4                   E4B11 row decode vs qsel_e4_ref.py (plain C). The NEON body is not run here.
#   make test-asan                 the same tests on a build with AddressSanitizer＋UndefinedBehaviorSanitizer (Linux, gcc/clang)
#   make fuzz [FUZZ_SECONDS=40]    sanitizer-built 0c-neural against mutated requests and damaged model files (qsel_fuzz.py)
#   make bench                     qsel_bench for this machine
#   make $(BUILD)/0c-neural        the desktop worker（0c-server 啟動）
#   make android NDK=<ndk root>    arm64 qsel_bench and libqsel.so for Android
#   make parity MODEL=<dir with model.onnx, model.onnx.data> PREPARE=<sequence-prepare-v2/fixtures.json>
#                                  convert, then compare with onnxruntime (needs onnx, onnxruntime)
#
# 建置旗標照慣例取 CPPFLAGS、CFLAGS、LDFLAGS（發行版的強化選項由此傳入）。
# x86-64 把 qsel.c 編兩份（一般 C 與 AVX2＋FMA），qsel_dispatch.c 依 CPU 選用；QSEL_NO_AVX2=1 強制一般 C 版。
BUILD ?= ../../../build/qsel
CC ?= cc
CFLAGS ?= -O3
override CFLAGS += -std=c11 -Wall -Wextra
LDLIBS = -lm -lpthread
PY ?= python3
SRC = qsel.c qsel.h qsel_f16.h qsel_e4.h qsel_variant.h qsel_dispatch.c qsel_win.h qsel_lowrank.h qsel_disk.h
ARCH := $(shell $(CC) -dumpmachine)
ifneq ($(findstring apple-darwin,$(ARCH)),)
# macOS：跟 App 一樣從 13.0 起都能跑（不指定時最低版本是建置機的系統版本）
MACOSX_MIN ?= 13.0
override CFLAGS += -mmacosx-version-min=$(MACOSX_MIN)
endif
ifneq ($(filter x86_64-%,$(ARCH)),)
# x86-64：兩份實作＋分派
QSEL_OBJS = $(BUILD)/qsel_base.o $(BUILD)/qsel_avx2.o $(BUILD)/qsel_dispatch.o $(BUILD)/qsel_lowrank.o $(BUILD)/qsel_disk.o
else
QSEL_OBJS = $(BUILD)/qsel.o $(BUILD)/qsel_lowrank.o $(BUILD)/qsel_disk.o
endif

.PHONY: all test test-f16 test-e4 test-asan fuzz bench android parity clean lowrank-test
all: $(BUILD)/libqsel.so $(BUILD)/qsel_bench $(BUILD)/0c-neural

$(BUILD)/qsel.o: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -c -o $@ qsel.c
$(BUILD)/qsel_base.o: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -DQSEL_VARIANT=base -c -o $@ qsel.c
$(BUILD)/qsel_avx2.o: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -mavx2 -mfma -mf16c -DQSEL_VARIANT=avx2 -c -o $@ qsel.c
$(BUILD)/qsel_dispatch.o: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -c -o $@ qsel_dispatch.c

$(BUILD)/qsel_lowrank.o: qsel_lowrank.c qsel_lowrank.h
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -c -o $@ qsel_lowrank.c
$(BUILD)/qsel_disk.o: qsel_disk.c qsel_disk.h
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -c -o $@ qsel_disk.c

$(BUILD)/libqsel.so: $(QSEL_OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -fPIC -shared -o $@ $(QSEL_OBJS) $(LDLIBS)

# 0c-neural：0c-server 啟動的原生 worker（worker.c）。內嵌原始碼的 SHA-256（依 WORKER_SOURCES 的順序串起來算，
# 跟 build_windows.cmd、scripts/hf_models.py 相同），打包時核對出貨的 worker 是這份原始碼建的。
WORKER_SOURCES = worker.c qsel.c qsel.h qsel_f16.h qsel_e4.h qsel_variant.h qsel_dispatch.c qsel_win.h qsel_lowrank.c qsel_lowrank.h qsel_disk.c qsel_disk.h
SOURCE_SHA = $(shell cat $(WORKER_SOURCES) | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-64)
$(BUILD)/0c-neural: $(WORKER_SOURCES) $(QSEL_OBJS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -DQSEL_SOURCE_SHA='"$(SOURCE_SHA)"' -o $@ worker.c $(QSEL_OBJS) $(LDLIBS)

# 大小計算的回歸測試（qsel_sizes_test.c 把 qsel.c 整份編進來測內部函式）。用 64 位元 off_t 建置，
# 32 位元平台才測得到「檔案大小放不下 size_t」：不開時 fstat 對 2 GiB 以上的檔案直接失敗。
$(BUILD)/qsel_sizes_test: qsel_sizes_test.c $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -D_FILE_OFFSET_BITS=64 -UNDEBUG -o $@ qsel_sizes_test.c qsel_lowrank.c qsel_disk.c $(LDLIBS)

# 碟型判斷（qsel_disk.c）：QSEL_DISK 覆寫、假的 sysfs 樹、真機探測。
$(BUILD)/qsel_disk_test: qsel_disk_test.c qsel_disk.c qsel_disk.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ qsel_disk_test.c

# 低秩輸出表（qsel_lowrank.c）：Go 轉檔器寫出小表的 LRTAB／COLD 與對照資料，C 端讀回並驗區間（需要 go）。
$(BUILD)/qsel_lowrank_test: qsel_lowrank_test.c qsel_lowrank.c qsel_lowrank.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -UNDEBUG -o $@ qsel_lowrank_test.c -lm
# Start-up check of the libm bounds used for certification: passes at the real tolerances, must fail at 1/1000 of them
$(BUILD)/qsel_cert_selfcheck_test: qsel_cert_selfcheck_test.c qsel.c qsel_lowrank.c qsel_disk.c $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DQSEL_TEST_HOOKS -UNDEBUG -o $@ qsel_cert_selfcheck_test.c qsel.c qsel_lowrank.c qsel_disk.c $(LDLIBS)

lowrank-test: $(BUILD)/qsel_lowrank_test $(BUILD)/qsel_cert_selfcheck_test
	$(BUILD)/qsel_cert_selfcheck_test
	rm -rf $(BUILD)/lr_fixture && mkdir -p $(BUILD)/lr_fixture
	cd ../../.. && QSEL_LR_FIXTURE=$(abspath $(BUILD))/lr_fixture go test ./internal/neural/qsel -run LowRankFixture -count=1
	$(BUILD)/qsel_lowrank_test $(BUILD)/lr_fixture

$(BUILD)/qsel_bench: qsel_bench.c $(QSEL_OBJS)
	$(CC) $(CFLAGS) -o $@ qsel_bench.c $(QSEL_OBJS) $(LDLIBS)

$(BUILD)/qsel_f16_test: qsel_f16_test.c qsel_f16.h
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ qsel_f16_test.c
ifneq ($(filter x86_64-%,$(ARCH)),)
$(BUILD)/qsel_f16_f16c_test: qsel_f16_f16c_test.c qsel_f16.h
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -mavx2 -mf16c -o $@ qsel_f16_f16c_test.c
F16C_CHECK = --f16c $(BUILD)/qsel_f16_f16c_test
else
F16C_CHECK =
endif

test-f16: $(BUILD)/qsel_f16_test $(if $(filter x86_64-%,$(ARCH)),$(BUILD)/qsel_f16_f16c_test)
	$(PY) -I qsel_f16_ref.py --exe $(BUILD)/qsel_f16_test --dump $(BUILD)/f16-bits.bin $(F16C_CHECK)

$(BUILD)/qsel_e4_test: qsel_e4_test.c qsel_e4.h qsel_f16.h
	@mkdir -p $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ qsel_e4_test.c

test-e4: $(BUILD)/qsel_e4_test
	$(PY) -I qsel_e4_ref.py --exe $(BUILD)/qsel_e4_test --dump $(BUILD)/e4-bits.bin

test: $(BUILD)/libqsel.so $(BUILD)/qsel_sizes_test $(BUILD)/qsel_disk_test test-f16 test-e4
	$(BUILD)/qsel_sizes_test
	rm -rf $(BUILD)/disk_fake && mkdir -p $(BUILD)/disk_fake && $(BUILD)/qsel_disk_test $(BUILD)/disk_fake
	$(PY) -I qsel_test.py --lib $(BUILD)/libqsel.so
	$(PY) -I qsel_e4_test.py --lib $(BUILD)/libqsel.so
ifneq ($(filter x86_64-%,$(ARCH)),)
	QSEL_NO_AVX2=1 $(PY) -I qsel_test.py --lib $(BUILD)/libqsel.so
	QSEL_NO_AVX2=1 $(PY) -I qsel_e4_test.py --lib $(BUILD)/libqsel.so
endif

# 記憶體越界、未定義行為：同一份測試在 ASan＋UBSan 建置上跑（函式庫經 ctypes 載入，所以 LD_PRELOAD 執行期），
# 再對 sanitizer 版 0c-neural 做一段 fuzz（qsel_fuzz.py）。make test-release 會跑這兩項與 make test。
SAN_FLAGS = -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined
SAN_BUILD = $(BUILD)/asan
SAN_PRELOAD = $(shell $(CC) -print-file-name=libasan.so) $(shell $(CC) -print-file-name=libubsan.so)
FUZZ_SECONDS ?= 40
$(SAN_BUILD)/libqsel.so $(SAN_BUILD)/0c-neural: $(WORKER_SOURCES)
	$(MAKE) BUILD=$(SAN_BUILD) CFLAGS='$(SAN_FLAGS)' LDLIBS='-lm -lpthread -fsanitize=address,undefined' $@

test-asan: $(SAN_BUILD)/libqsel.so
	LD_PRELOAD='$(SAN_PRELOAD)' ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
		$(PY) -I qsel_test.py --lib $(SAN_BUILD)/libqsel.so
ifneq ($(filter x86_64-%,$(ARCH)),)
	QSEL_NO_AVX2=1 LD_PRELOAD='$(SAN_PRELOAD)' ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
		$(PY) -I qsel_test.py --lib $(SAN_BUILD)/libqsel.so
endif

fuzz: $(SAN_BUILD)/0c-neural
	$(PY) -I qsel_fuzz.py --worker $(SAN_BUILD)/0c-neural --seconds $(FUZZ_SECONDS) --out $(SAN_BUILD)/fuzz-failure

bench: $(BUILD)/qsel_bench

NDK_CC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
android: $(SRC) qsel_bench.c
	@test -n "$(NDK)" || { echo "set NDK"; exit 1; }
	@mkdir -p $(BUILD)/android-arm64
	$(NDK_CC) -O3 -std=c11 -Wall -Wextra -o $(BUILD)/android-arm64/qsel_bench qsel_bench.c qsel.c qsel_lowrank.c qsel_disk.c -lm
	$(NDK_CC) -O3 -std=c11 -Wall -Wextra -fPIC -shared -o $(BUILD)/android-arm64/libqsel.so qsel.c qsel_lowrank.c qsel_disk.c -lm

parity: $(BUILD)/libqsel.so
	@test -n "$(MODEL)" || { echo "set MODEL"; exit 1; }
	$(PY) -I qsel_convert.py --model $(MODEL)/model.onnx --data $(MODEL)/model.onnx.data --out $(BUILD)/model.qsel
	$(PY) -I qsel_parity.py --lib $(BUILD)/libqsel.so --qsel $(BUILD)/model.qsel --onnx $(MODEL)/model.onnx \
		$(if $(PREPARE),--prepare $(PREPARE)) --random 50

clean:
	rm -rf $(BUILD)
