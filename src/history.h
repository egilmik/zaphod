#ifndef HISTORY_H
#define HISTORY_H

#include <cstdint>
#include <cstring>
#include <memory>
#include <algorithm>
#include "params.h"
#include "bitboard.h"
#include "move.h"
#include "board.h"
#include "largepages.h"


using namespace zaphod::params;

class History {
public:

	static constexpr int CONT_PLIES = 4;
	static constexpr int contOffset[CONT_PLIES] = {1,2,4,6};
    static constexpr int contCorrectionOffset[CONT_PLIES] = { 0,1,3,5 };


	using ContSlice = int16_t[14][64];

    struct CorrectionEntry {
        // With |bonus| <= CORRECTION_BONUS_MAX (256) an update keeps |value|
        // within CORRECTION_LIMIT (1024), so 16 bits hold it exactly.
        int16_t value = 0;

        inline void update(int32_t bonus) {
            int32_t v = value;
            v += bonus - v * std::abs(bonus) / CORRECTION_LIMIT;
            value = static_cast<int16_t>(v);
        }

        [[nodiscard]] inline operator int32_t() const {
            return value;
        }
    };


    inline void age() {
        for (int stm = 0; stm < 2; stm++) {
            for (int from = 0; from < 64; from++) {
                for (int to = 0; to < 64; to++) {
                    for (int fromThreat = 0; fromThreat < 2; fromThreat++) {
                        for (int toThreat = 0; toThreat < 2; toThreat++) {
                            int value = butterfly[stm][from][to][fromThreat][toThreat];
                            butterfly[stm][from][to][fromThreat][toThreat] = static_cast<int16_t>(value * butterflyAging() / 1000);
                        }
                    }
                }
            }
        }

    }

    [[nodiscard]] inline ContSlice* contSlice(BitBoardEnum prevPiece, uint32_t prevTo) {
        return continuation->slice(prevPiece, prevTo);
    }

    [[nodiscard]] inline int32_t contScore(ContSlice* const* slices, BitBoardEnum piece, uint32_t to, int ply) {
	    if(slices[ply]){
		    return (*slices[ply])[piece][to];
	    }
	    return 0;
    }

    inline void updateContScore(ContSlice* const* slices, BitBoardEnum piece, uint32_t to, int32_t bonus) {
        for (int i = 0; i < CONT_PLIES; i++) {
            if (!slices[i]) {
                continue;
            }
            int32_t value = (*slices[i])[piece][to];
            value += bonus - value * std::abs(bonus) / maxContHistory();
            (*slices[i])[piece][to] = static_cast<int16_t>(value);
        }
    }

    inline void updateCapturedPiece(BitBoardEnum piece, uint32_t to, BitBoardEnum capturedPiece, int32_t bonus) {
        int32_t value = capturedPieceHistory[piece][to][capturedPiece];
        value += bonus - value * std::abs(bonus) / maxCapturePieceHistoryBonus();
        capturedPieceHistory[piece][to][capturedPiece] = static_cast<int16_t>(value);
    }

    inline int32_t capturedPieceScore(BitBoardEnum movedPiece, uint32_t to, BitBoardEnum capturedPiece) {
        return capturedPieceHistory[movedPiece][to][capturedPiece];
    }


    inline void updateButterflyScore(BitBoardEnum color, Move move, BitBoard threats, int32_t bonus) {
        int stm = (color == Black);
        int toAttacked = ((1ULL << move.to()) & threats) != 0;
        int fromAttacked = ((1ULL << move.from()) & threats) != 0;
        int32_t value = butterfly[stm][move.from()][move.to()][fromAttacked][toAttacked];
        value += bonus - value * std::abs(bonus) / maxButterflyHistory();
        butterfly[stm][move.from()][move.to()][fromAttacked][toAttacked] = static_cast<int16_t>(value);
    }

    [[nodiscard]] inline int32_t butterflyScore(BitBoardEnum color, Move move, BitBoard threats) {
        int stm =  (color == Black);        
        
        int toAttacked = ((1ULL << move.to()) & threats) != 0;
        int fromAttacked = ((1ULL << move.from()) & threats) != 0;
        
        return butterfly[stm][move.from()][move.to()][fromAttacked][toAttacked];
    }

    [[nodiscard]] inline int32_t pieceToScore(BitBoardEnum piece, Move move, BitBoard threats) {
        int toAttacked = ((1ULL << move.to()) & threats) != 0;
        int fromAttacked = ((1ULL << move.from()) & threats) != 0;

        return pieceTo[piece][move.to()][fromAttacked][toAttacked];
    }

    inline void updatePieceToScore(BitBoardEnum piece, Move move, BitBoard threats, int32_t bonus) {
        int toAttacked = ((1ULL << move.to()) & threats) != 0;
        int fromAttacked = ((1ULL << move.from()) & threats) != 0;
        int32_t value = pieceTo[piece][move.to()][fromAttacked][toAttacked];
        value += bonus - value * std::abs(bonus) / maxPieceToHistory();
        pieceTo[piece][move.to()][fromAttacked][toAttacked] = static_cast<int16_t>(value);
    }

    // Tables for scoring many quiet moves at once, see
    // MoveGenerator::scoreQuietMoves().
    using ButterflySide = int16_t[64][64][2][2];
    using PieceToTable = int16_t[14][64][2][2];
    [[nodiscard]] const ButterflySide& butterflyTable(int stm) const { return butterfly[stm]; }
    [[nodiscard]] const PieceToTable& pieceToTable() const { return pieceTo; }

    // Stands in for a missing continuation slice: every score in it is 0.
    alignas(64) static inline const ContSlice zeroSlice = {};

    [[nodiscard]] inline int corrIndex(BitBoard key) const {
        return static_cast<int>(key & (CORRECTION_SIZE - 1));
    }

    
    [[nodiscard]] inline ContSlice* contCorrectionSlice(BitBoardEnum prevPiece, uint32_t prevTo) {
        return contCorrectionHistory->slice(prevPiece, prevTo);
    }

    [[nodiscard]] inline int32_t contCorrectionScore(ContSlice* const* slices, BitBoardEnum piece, uint32_t to, int ply) {
        if (slices[ply]) {
            return (*slices[ply])[piece][to];
        }
        return 0;
    }

    inline void updateContCorrectionScore(ContSlice* const* slices, BitBoardEnum piece, uint32_t to, int diff, int depth) {
        int bonus = std::clamp(diff * depth / 8, -CORRECTION_BONUS_MAX, CORRECTION_BONUS_MAX);

        for (int i = 0; i < CONT_PLIES; i++) {
            if (!slices[i]) {
                continue;
            }
            int32_t value = (*slices[i])[piece][to];
            value += bonus - value * std::abs(bonus) / CORRECTION_LIMIT;
            (*slices[i])[piece][to] = static_cast<int16_t>(value);
        }
    }

    // Returns the correction in centipawns, already de-scaled.
    [[nodiscard]] inline int correction(BitBoardEnum stm, HashKeys keys) const {
        int side = (stm == Black);
        int sum = corrHist->pawnCorrection[side][corrIndex(keys.pawnHash)] * pawnCorrectionWeight();
        sum += corrHist->nonPawnCorrection[0][side][corrIndex(keys.nonPawnKey[0])] * nonPawnCorrectionWeight();
        sum += corrHist->nonPawnCorrection[1][side][corrIndex(keys.nonPawnKey[1])] * nonPawnCorrectionWeight();
        sum += corrHist->minorPieceCorrection[side][corrIndex(keys.minorPieceKey)] * minorCorrectionWeight();
        sum += corrHist->majorPieceCorrection[side][corrIndex(keys.majorPieceKey)] * majorCorrectionWeight();

        return sum/CORRECTION_LIMIT;
        
    }

    // diff = bestScore - rawStaticEval, in centipawns
    inline void updateCorrection(BitBoardEnum stm, HashKeys keys, int diff, int depth) {
        int side = (stm == Black);

        int bonus = std::clamp(diff * depth / 8,-CORRECTION_BONUS_MAX,CORRECTION_BONUS_MAX);
        corrHist->pawnCorrection[side][corrIndex(keys.pawnHash)].update(bonus);
        corrHist->nonPawnCorrection[0][side][corrIndex(keys.nonPawnKey[0])].update(bonus);
        corrHist->nonPawnCorrection[1][side][corrIndex(keys.nonPawnKey[1])].update(bonus);
        corrHist->minorPieceCorrection[side][corrIndex(keys.minorPieceKey)].update(bonus);
        corrHist->majorPieceCorrection[side][corrIndex(keys.majorPieceKey)].update(bonus);
    }

    void clear() {
        std::memset(&butterfly, 0, sizeof(butterfly));
		continuation->clear();
        std::memset(&capturedPieceHistory, 0, sizeof(capturedPieceHistory));
        std::memset(&pieceTo, 0, sizeof(pieceTo));
        std::memset(&corrHist->pawnCorrection, 0, sizeof(corrHist->pawnCorrection));
        std::memset(&corrHist->nonPawnCorrection, 0, sizeof(corrHist->nonPawnCorrection));
        std::memset(&corrHist->minorPieceCorrection, 0, sizeof(corrHist->minorPieceCorrection));
        std::memset(&corrHist->majorPieceCorrection, 0, sizeof(corrHist->majorPieceCorrection));
        contCorrectionHistory->clear();
    }

private:

    

    // The gravity updates keep every score within about the table's maximum
    // (at most 32000), so 16 bits hold them exactly and the tables take half
    // the cache.
    // [stm][from][to][from attacked][to attacked]
    int16_t butterfly[2][64][64][2][2] = {};
    // The captured piece is All for a promotion or an en passant capture, where
    // the destination square is empty, so that dimension holds one slot more
    // than there are pieces.
    int16_t capturedPieceHistory[14][64][15] = {};
    int16_t pieceTo[14][64][2][2] = {};

	// A continuation table is cleared lazily: clear() only starts a new
	// generation, and a slice still stamped with an older one is zeroed the
	// first time it is handed out. Every read and write goes through
	// slice(), so the scores seen are the same as after zeroing everything,
	// without writing megabytes for the slices a search never reaches.
	struct ContTable {
		int16_t data[14][64][14][64] = {};
		uint16_t stamp[14][64] = {};
		uint16_t generation = 1;

		[[nodiscard]] inline ContSlice* slice(BitBoardEnum prevPiece, uint32_t prevTo) {
			ContSlice* s = &data[prevPiece][prevTo];
			uint16_t& st = stamp[prevPiece][prevTo];
			if (st != generation) [[unlikely]] {
				std::memset(s, 0, sizeof(ContSlice));
				st = generation;
			}
			return s;
		}

		void clear() {
			if (++generation == 0) {
				// Wrapped around: no stamp may match by accident.
				std::memset(stamp, 0, sizeof(stamp));
				generation = 1;
			}
		}
	};

	LargePages::Ptr<ContTable> continuation = LargePages::make<ContTable>();


    // Corrections

    static constexpr int CORRECTION_SIZE = 16384;
    static constexpr int CORRECTION_BONUS_MAX = 256;
    static constexpr int CORRECTION_LIMIT = 1024;

    struct CorrectionHistory {
        // [stm][pawn key]
        CorrectionEntry pawnCorrection[2][CORRECTION_SIZE] = {};
        CorrectionEntry nonPawnCorrection[2][2][CORRECTION_SIZE] = {};
        CorrectionEntry minorPieceCorrection[2][CORRECTION_SIZE] = {};
        CorrectionEntry majorPieceCorrection[2][CORRECTION_SIZE] = {};
    };

    LargePages::Ptr<CorrectionHistory> corrHist = LargePages::make<CorrectionHistory>();
    LargePages::Ptr<ContTable> contCorrectionHistory = LargePages::make<ContTable>();

};

#endif
