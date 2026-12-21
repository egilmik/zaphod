#ifndef MOVEGENERATOR_H
#define MOVEGENERATOR_H

#include "board.h"
#include "move.h"
#include <vector>
#include <utility>
#include "history.h"
#include "ttable.h"
#include "see.h"

enum Stage {
    TT_MOVE,
    GEN_NOISY,
    GOOD_NOISY,
    GEN_QUIET,
    QUIET,
    BAD_NOISY,
    END
};

struct ScoredMove {
    // Sort key: the score in the high 32 bits, see MoveGenerator::makeKey().
    int64_t key = 0;
    Move move;
    // Static exchange evaluation of a capture, valid when hasSee is set. It
    // lies between minus the capturing and the captured piece's value.
    int16_t see = 0;
    bool hasSee = false;
    // False while the score is only an upper bound, see
    // MoveGenerator::pickBestNoisy().
    bool exact = true;

    int score() const { return static_cast<int>(key >> 32); }
};
static_assert(sizeof(ScoredMove) == 16);

class MoveGenerator {

    public:
        void static generateMoves(Board &board,MoveList &moveList);
        void init(Board &board, Move ttMove, bool onlyCaptures, History *hist, History::ContSlice* const* cont = nullptr);
        Move next();

        int getLegalMoves() {
            return noisyCount + quietCount;
        }

        // When set, the TT entries of the positions after the noisy moves
        // are prefetched as soon as those moves are generated.
        void setPrefetchTable(const TTable* table) {
            prefetchTable = table;
        }

        // SEE of the move next() returned last. Reuses the value worked out
        // while ordering the captures when there is one.
        int seeOfLastMove(Move move) {
            if (lastHasSee) return lastSee;
            return See::see(*board, move.from(), move.to(), board->getSideToMove());
        }

        void skipQuiet() {
            skipQuiets = true;
        }


        ScoredMove noisyMoves[256];
        ScoredMove quietMoves[256];
	    int noisyCount = 0;
	    int quietCount = 0;

    private:
        void generatePawnMoves(Board &board,MoveList &moveList, int kingSquare, BitBoard pinned, BitBoard snipers);
        void generateKingMoves(Board &board, MoveList &moveList, BitBoard checkers, int kingSquare, BitBoard pinned, BitBoard snipers);

        BitBoard static makeLegalMoves(Board& board, BitBoard moves, BitBoard pinned, BitBoard checkMask, BitBoard snipers, int fromSq, int kingSquare);
        BitBoard static pawnAttacks(Board& board, BitBoardEnum color);
        BitBoard static pawnAttacks(BitBoard pawns, BitBoardEnum color);
        void computeKingDanger();
        // Squares the side to move's king cannot go to.
        BitBoard kingDanger() {
            if (!kingDangerValid) {
                computeKingDanger();
                kingDangerValid = true;
            }
            return kingDangerMask;
        }
        int generateCastlingMoves(int kingSq, Move out[2]);

        bool isMoveLegal(Move move);
        bool isMoveLegalSliders(Move move, bool isCapture, BitBoard moves, BitBoard pieceBoard, BitBoard enemyBoard, BitBoard emptySquares);

	    inline void addNoisy(Move m){ noisyMoves[noisyCount++] = { 0, m, 0, false, true }; }
	    inline void addQuiet(Move m){ quietMoves[quietCount++] = { 0, m, 0, false, true }; }

        void generatePawnNoisy();
        void generatePawnQuiet();
        void generateKnightNoisy();
        void generateKnightQuiet();
        void generateBishopNoisy();
        void generateBishopQuiet();
        void generateRookNoisy();
        void generateRookQuiet();
        void generateQueenNoisy();
        void generateQueenQuiet();
        void generateKingNoisy();
        void generateKingQuiet();
        
        // Moves are handed out best first: highest score, ties broken by the
        // lowest move value. That is a total order, so picking the best of
        // the remaining moves on demand gives the same sequence as sorting
        // the list up front, without sorting what a cutoff never reaches.
        // Higher score first, then the lower move value: one signed 64 bit
        // key orders both.
        static inline int64_t makeKey(int score, Move move) {
            return (static_cast<int64_t>(score) << 32) | static_cast<int64_t>(0xFFFFFFFFu - move.value);
        }

        // Expects key to be set for every move from `from` on.
        // Keys are unique (no two moves share a value), so the maximum is
        // one move whichever way it is searched for. Two running maxima, for
        // the even and odd positions, halve the chain of dependent compares.
        static inline void pickBest(ScoredMove* moves, int from, int count) {
            int best = from;
            int64_t bestKey = moves[from].key;
            int best2 = from;
            int64_t bestKey2 = bestKey;
            int i = from + 1;
            for (; i + 1 < count; i += 2) {
                const int64_t k = moves[i].key;
                const int64_t k2 = moves[i + 1].key;
                best = k > bestKey ? i : best;
                bestKey = k > bestKey ? k : bestKey;
                best2 = k2 > bestKey2 ? i + 1 : best2;
                bestKey2 = k2 > bestKey2 ? k2 : bestKey2;
            }
            if (i < count) {
                const int64_t k = moves[i].key;
                best = k > bestKey ? i : best;
                bestKey = k > bestKey ? k : bestKey;
            }
            best = bestKey2 > bestKey ? best2 : best;
            if (best != from) {
                std::swap(moves[from], moves[best]);
            }
        }

        void sortNoisyMoves();
        void pickBestNoisy();
        void scoreQuietMoves();

        Board* board;
        History* history;
        const TTable* prefetchTable = nullptr;
	    History::ContSlice* const* contSlices = nullptr;
        
            
        int noisyIdx = 0;        
        int quietIdx = 0;
        Stage currentStage = TT_MOVE;
        Move ttMove{};
        int kingSquare = 0;
        BitBoard checkMask = 0;
        BitBoard kingDangerMask = 0;
        bool kingDangerValid = false;
        bool onlyNoisy = false;
        bool ttMoveFound = false;
        bool skipQuiets = false;
        bool lastHasSee = false;
        int lastSee = 0;
};

#endif
