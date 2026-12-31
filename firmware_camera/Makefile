board = EVBTINY

# Racine du SDK : ton installation par défaut, ou make COLIBRY_SDK_PATH=...
COLIBRY_SDK_PATH ?= $(HOME)/colibryNPU_SDK

APP = person_cam
APP_SRCS  = $(CURDIR)/main.cpp
APP_SRCS += $(CURDIR)/postprocess.cpp
APP_SRCS += $(CURDIR)/tracker.cpp

CFLAGS = -O2
CFLAGS += -I $(CURDIR)

# Cadence caméra : make clean all toflash fps=15
fps ?= 20
CFLAGS += -DAPP_VIDEO_FPS=$(fps)

# Seuils de confiance : make clean all toflash garder=0.40 creer=0.50
garder ?= 0.40
creer ?= 0.50
CFLAGS += -DPP_CONF_THRESHOLD=$(garder)f -DTRK_SCORE_HIGH=$(creer)f

include ${COLIBRY_SDK_PATH}/components_drivers/BOARDS/colibry_board.mk
include ${COLIBRY_SDK_PATH}/riscv_runtime/runtime.mk

custom:
