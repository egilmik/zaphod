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
#include <cassert>

#include "bitboard.h"
#include "largepages.h"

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

    // Feature index of a piece on a square, from white's and from black's
    // point of view. Same as encodeFeature(plane_index_from_piece(piece)).
    struct FeatureTable {
        uint16_t index[15][64][2] = {};
        constexpr FeatureTable() {
            // BitBoardEnum to plane: R,N,B,Q,K,P -> 3,1,2,4,5,0, black +6.
            constexpr int planeOfType[7] = { -1, 3, 1, 2, 4, 5, 0 };
            for (int piece = 0; piece < 15; ++piece) {
                if (piece == White || piece == Black || piece == All) continue;
                const bool black = piece > Black;
                const int plane = planeOfType[black ? piece - Black : piece] + (black ? 6 : 0);
                const int planeFlipped = plane < 6 ? plane + 6 : plane - 6;
                for (int sq = 0; sq < 64; ++sq) {
                    index[piece][sq][0] = static_cast<uint16_t>(plane * 64 + sq);
                    index[piece][sq][1] = static_cast<uint16_t>(planeFlipped * 64 + (sq ^ 56));
                }
            }
        }
    };
    inline constexpr FeatureTable featureTable{};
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

    NNUEQ() : net(LargePages::make<Network>()),
              stack(LargePages::makeArray<AccumulatorEntry>(MAX_STACK)),
              deltas(LargePages::makeArray<Delta>(MAX_STACK)) {}

    bool load(const std::string& path);
    bool loadEmbedded();
    int forward(BitBoardEnum stm);

    // With no move open the change is applied to the current accumulator
    // right away (used to set up a position). Between beginMove() and
    // endMove() it is recorded, and only applied once the position is
    // evaluated.
    void addPiece(BitBoardEnum piece, int sq) {
        if (!isInitialized) return;
        const uint16_t* f = featureTable.index[piece][sq];
        if (recording) record(true, f[0], f[1]);
        else applyDirect(true, f[0], f[1]);
    }
    void removePiece(BitBoardEnum piece, int sq) {
        if (!isInitialized) return;
        const uint16_t* f = featureTable.index[piece][sq];
        if (recording) record(false, f[0], f[1]);
        else applyDirect(false, f[0], f[1]);
    }

    // The deltas of a plain move, after an optional capture on its target
    // square: the same lists addPiece() and removePiece() would record for
    // remove(captured, to), add(piece, to), remove(piece, from), where
    // nothing can cancel out. Only between beginMove() and endMove().
    void recordPlainMove(BitBoardEnum piece, int from, int to, BitBoardEnum captured) {
        if (!isInitialized) return;
        assert(recording);
        Delta& d = deltas[top];
        const uint16_t* ft = featureTable.index[piece][to];
        const uint16_t* ff = featureTable.index[piece][from];
        d.add[0][0] = ft[0];
        d.add[0][1] = ft[1];
        d.nAdd = 1;
        int n = 0;
        if (captured != All) {
            const uint16_t* fc = featureTable.index[captured][to];
            d.sub[0][0] = fc[0];
            d.sub[0][1] = fc[1];
            n = 1;
        }
        d.sub[n][0] = ff[0];
        d.sub[n][1] = ff[1];
        d.nSub = static_cast<uint8_t>(n + 1);
    }

    // A new accumulator on top of the stack, for the move about to be made.
    void beginMove() {
        ++top;
        Delta& d = deltas[top];
        d.nAdd = 0;
        d.nSub = 0;
        stack[top].computed = false;
        stack[top].evalValid[0] = false;
        stack[top].evalValid[1] = false;
        recording = true;
    }
    void endMove() { recording = false; }

    // Back to the accumulator before the last move. Unmaking the move must
    // not report its piece changes, the old accumulator is already there.
    void undoMove() { --top; }

    void clear();

    int64_t VectorizedSCReLU_AVX2(const int16_t* __restrict stmAcc, const int16_t* __restrict nstmAcc, const int16_t* __restrict wStm, const int16_t* __restrict wNstm);

    static int plane_index_from_piece(BitBoardEnum piece);
    static int featureIndex(BitBoardEnum piece, int sq, int perspective) {
        return featureTable.index[piece][sq][perspective];
    }
    static int encodeFeature(int piece, int sq, BitBoardEnum color);


private:
    struct alignas(64) AccumulatorEntry {
        // [perspective][hidden], perspective 0 is white.
        int16_t values[2][H];
        bool computed;
        // forward() of these values, per side to move.
        bool evalValid[2];
        int eval[2];
    };

    struct Delta {
        uint8_t nAdd;
        uint8_t nSub;
        // Feature index for [white perspective, black perspective].
        uint16_t add[MAX_DELTAS][2];
        uint16_t sub[MAX_DELTAS][2];
    };

    void record(bool add, int featureWhite, int featureBlack) {
        Delta& d = deltas[top];

        // An add and a remove of the same feature cancel out, as when a piece
        // is put on a square and taken off it again within one move (promotion).
        if (add) {
            for (int k = 0; k < d.nSub; ++k) {
                if (d.sub[k][0] == featureWhite) {
                    d.sub[k][0] = d.sub[d.nSub - 1][0];
                    d.sub[k][1] = d.sub[d.nSub - 1][1];
                    --d.nSub;
                    return;
                }
            }
            assert(d.nAdd < MAX_DELTAS);
            d.add[d.nAdd][0] = (uint16_t)featureWhite;
            d.add[d.nAdd][1] = (uint16_t)featureBlack;
            ++d.nAdd;
        }
        else {
            for (int k = 0; k < d.nAdd; ++k) {
                if (d.add[k][0] == featureWhite) {
                    d.add[k][0] = d.add[d.nAdd - 1][0];
                    d.add[k][1] = d.add[d.nAdd - 1][1];
                    --d.nAdd;
                    return;
                }
            }
            assert(d.nSub < MAX_DELTAS);
            d.sub[d.nSub][0] = (uint16_t)featureWhite;
            d.sub[d.nSub][1] = (uint16_t)featureBlack;
            ++d.nSub;
        }
    }


    void applyDirect(bool add, int featureWhite, int featureBlack);
    void refresh(int index);

    // Set to true when network is loaded.
    bool isInitialized = false;
    LargePages::Ptr<Network> net;
    LargePages::ArrayPtr<AccumulatorEntry> stack;
    LargePages::ArrayPtr<Delta> deltas;
    int top = 0;
    bool recording = false;
    
    static constexpr int16_t SCALE = 400;
    static constexpr int16_t QA = 255;
    static constexpr int16_t QB = 64;
};

#endif
