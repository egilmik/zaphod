#ifndef NNUEQ_H
#define NNUEQ_H

#include <string>
#include <array>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <memory>

#include "bitboard.h"

namespace NNUE{
    constexpr int IN = 768;
    constexpr int H = 512;
    constexpr int OUT = 1;

    struct Network {
        alignas(32) std::array<int16_t, IN*H>  l0w;
        alignas(32) std::array<int16_t, H>  l0b;
        alignas(32) std::array<int16_t, H*2>  l1w;
        int16_t l1b;
    };
}

using namespace NNUE;

class NNUEQ {
public:
    // Deepest stack of moves the accumulator can follow. Matches the move
    // history of Board, a null move does not use an entry.
    static constexpr int MAX_STACK = 1024;

    // A move adds and removes at most this many features per perspective,
    // after an add and a remove of the same feature cancel out.
    static constexpr int MAX_DELTAS = 4;

    NNUEQ() : net(std::make_unique<Network>()),
              stack(std::make_unique<AccumulatorEntry[]>(MAX_STACK)),
              deltas(std::make_unique<Delta[]>(MAX_STACK)) {}

    bool load(const std::string& path);
    bool loadEmbedded();
    int forward(BitBoardEnum stm);

    // With no move open the change is applied to the current accumulator
    // right away (used to set up a position). Between beginMove() and
    // endMove() it is recorded, and only applied once the position is
    // evaluated.
    void addPiece(BitBoardEnum piece, int sq);
    void removePiece(BitBoardEnum piece, int sq);

    // A new accumulator on top of the stack, for the move about to be made.
    void beginMove() {
        ++top;
        Delta& d = deltas[top];
        d.nAdd = 0;
        d.nSub = 0;
        stack[top].computed = false;
        recording = true;
    }
    void endMove() { recording = false; }

    // Back to the accumulator before the last move. Piece changes made while
    // unmaking that move must not reach the network, see setIgnoreUpdates.
    void undoMove() { --top; }

    void setIgnoreUpdates(bool ignore) { ignoring = ignore; }

    void clear();

    int64_t VectorizedSCReLU_AVX2(const int16_t* __restrict stmAcc, const int16_t* __restrict nstmAcc, const int16_t* __restrict wStm, const int16_t* __restrict wNstm);

    static int plane_index_from_piece(BitBoardEnum piece);
    static int encodeFeature(int piece, int sq, BitBoardEnum color);


private:
    struct alignas(64) AccumulatorEntry {
        // [perspective][hidden], perspective 0 is white.
        int16_t values[2][H];
        bool computed;
    };

    struct Delta {
        uint8_t nAdd;
        uint8_t nSub;
        // Feature index for [white perspective, black perspective].
        uint16_t add[MAX_DELTAS][2];
        uint16_t sub[MAX_DELTAS][2];
    };

    void record(bool add, int featureWhite, int featureBlack);
    void applyDirect(bool add, int featureWhite, int featureBlack);
    void refresh(int index);

    // Set to true when network is loaded.
    bool isInitialized = false;
    std::unique_ptr<Network> net;
    std::unique_ptr<AccumulatorEntry[]> stack;
    std::unique_ptr<Delta[]> deltas;
    int top = 0;
    bool recording = false;
    bool ignoring = false;
    
    int16_t SCALE = 400;
    int16_t QA = 255;
    int16_t QB = 64;
};

#endif
