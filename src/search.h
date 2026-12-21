#ifndef SEARCH_H
#define SEARCH_H

#include "board.h"
#include <vector>
#include "movegenerator.h"
#include <iostream>
#include <chrono>
#include "ttable.h"
#include "nnueq.h"
#include "history.h"
#include "largepages.h"

struct Score {
    int depth = 0;
    int score = -100000;
    Move bestMove;
};

struct SearchStack {
    int checkExt = 0;
    bool isNullMove = false;
    int staticEval = 0;
    int rawStaticEval = 0;
    BitBoardEnum movedPiece = All;
    Move move = 0;
};

struct SearchLimits {
    int depthLimit = -1;
    int nodeLimit = -1;
    int timeLimit = -1;
};

class Search {
    public:
        Search();
        unsigned long long evaluatedNodes = 0;
        int64_t lowerBoundHit = 0;
        int64_t upperBoundHit = 0;
        int64_t qsearchTTHit = 0;
        int64_t exactHit = 0;
        int64_t lmrHit = 0;
        int64_t lmrResearchHit = 0;
        int64_t aspirationHighResearchHit = 0;
        int64_t aspirationLowResearchHit = 0;
        int64_t reverseFutilityPruningHit = 0;
        int64_t futilityPruningHit = 0;
        int64_t nullMoveHit = 0;
        int64_t razoringEntryHit, razoringReturnHit = 0;
        int64_t qsearchFutilityPruningHit;
        int64_t qsearchMoveCounterPruningHit;
        Score search(Board &board, SearchLimits limits);
        int negamax(Board &board, int depth, int alpha, int beta, int ply, bool pvNode);
        int qsearch(Board &board, int alpha, int beta, int depth, int ply, bool pvNode);
        int evaluate(Board &board);

        bool isSearchStopped();
        void prefetchChild(Board& board, Move move);
        bool isSearchStoppedSoft();

        int drawScore();

        void setNewGame();
        
        int currentFinishedDepth = 0;
        int maxQuinesenceDepthThisSearch = 0;
        int maxPlyThisIteration = 0;

        const int MATESCORE = 30000;
        constexpr static int MAXPLY = 255;

        const int MATE_IN_MAX = MATESCORE - MAXPLY;   // 29745

        int scoreToTT(int score, int ply) {
            if (score >= MATE_IN_MAX) return score + ply;
            if (score <= -MATE_IN_MAX) return score - ply;
            return score;
        }
        int scoreFromTT(int score, int ply) {
            if (score >= MATE_IN_MAX) return score - ply;
            if (score <= -MATE_IN_MAX) return score + ply;
            return score;
        }

        void setPrintInfo(bool on) {
            printInfo = on;
        };

        void setTTSize(int size) {
            tt.setSize(size);
        }

    private:
        // Raw static evaluations by position. The evaluation only depends on
        // the position, so this saves recomputing it for positions the
        // search visits again (iterative deepening, re-searches) that the TT
        // has no static eval for, which includes every qsearch node.
        // An entry holds bits 16 to 63 of the key and the evaluation in the
        // low 16 bits. The index is the low EVAL_CACHE_BITS (at least 16)
        // bits of the key, so the whole key is compared.
        static constexpr int EVAL_CACHE_BITS = 16;
        static constexpr uint64_t EVAL_CACHE_SIZE = uint64_t(1) << EVAL_CACHE_BITS;
        LargePages::ArrayPtr<uint64_t> evalCache = LargePages::makeArray<uint64_t>(EVAL_CACHE_SIZE);

	LargePages::ArrayPtr<MoveGenerator> moveGenStack = LargePages::makeArray<MoveGenerator>(MAXPLY + 1);

        Score bestMoveIteration;        
        TTable tt = TTable(256);
        History history;
        int currentTargetDepth = 0;
        int64_t startTime = 0;
        int64_t maxSearchTime = 0;
        bool stopSearch = false;
        SearchLimits limits;
        SearchStack ss[MAXPLY + 1];
        bool printInfo = true;
          
};
#endif
