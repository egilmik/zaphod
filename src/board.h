#ifndef BOARD_H
#define BOARD_H

#include <string>
#include <map>
#include "bitboard.h"
#include "move.h"
#include "zobrist.h"
#include <array>
#include "nnueq.h"
#include <span>

struct alignas(64) MoveUndoInfo {
    Move move = 0; // 2 byte

    uint8_t sideToMove = static_cast<uint8_t>(BitBoardEnum::White); // 1 byte
    uint8_t capturedPiece = static_cast<uint8_t>(BitBoardEnum::All); // 1 byte
    uint8_t movedPiece = static_cast<uint8_t>(BitBoardEnum::All); // 1 byte
    uint8_t castleMask = 0; // 1 byte

    BitBoard checkers = 0;
    BitBoard snipers = 0;
    BitBoard pins = 0;
    BitBoard threats = 0;

    int8_t halfMoveClock = 0; // 1 byte
    int8_t fullMoveClock = 1;
    int8_t enPassantSqCopy = -1; // 1 byte
    bool pinsValid = false;
    bool threatsValid = false;
    int16_t irreversiblePly = 0;
};

struct HashKeys {
    uint64_t hashKey = 0; // 8 byte
    uint64_t pawnHash = 0;
    uint64_t nonPawnKey[2] = {};
    uint64_t minorPieceKey = 0;
    uint64_t majorPieceKey = 0;
};

class Board {

    public:
        Board();

        static constexpr BitBoard FileGHMask = 0b0000001100000011000000110000001100000011000000110000001100000011;
        static constexpr BitBoard FileABMask = 0b1100000011000000110000001100000011000000110000001100000011000000;
        static constexpr BitBoard FileAMask = 0b1000000010000000100000001000000010000000100000001000000010000000;
        static constexpr BitBoard FileBMask = 0b100000001000000010000000100000001000000010000000100000001000000;
        static constexpr BitBoard FileCMask = 0b10000000100000001000000010000000100000001000000010000000100000;
        static constexpr BitBoard FileDMask = 0b1000000010000000100000001000000010000000100000001000000010000;
        static constexpr BitBoard FileEMask = 0b100000001000000010000000100000001000000010000000100000001000;
        static constexpr BitBoard FileFMask = 0b10000000100000001000000010000000100000001000000010000000100;
        static constexpr BitBoard FileGMask = 0b1000000010000000100000001000000010000000100000001000000010;
        static constexpr BitBoard FileHMask = 0b100000001000000010000000100000001000000010000000100000001;        

        static constexpr BitBoard Rank1Mask = 0xFF;
        static constexpr BitBoard Rank2Mask = Rank1Mask << (8 * 1);
        static constexpr BitBoard Rank3Mask = Rank1Mask << (8 * 2);
        static constexpr BitBoard Rank4Mask = Rank1Mask << (8 * 3);
        static constexpr BitBoard Rank5Mask = Rank1Mask << (8 * 4);
        static constexpr BitBoard Rank6Mask = Rank1Mask << (8 * 5);
        static constexpr BitBoard Rank7Mask = Rank1Mask << (8 * 6);
        static constexpr BitBoard Rank8Mask = Rank1Mask << (8 * 7);

        // Converst a square to unit64 with the appropriate bits set.
        static constexpr BitBoard sqBB[64] = {1,
                                        2,  
                                        4,
                                        8,
                                        16,
                                        32,
                                        64,
                                        128,
                                        256,
                                        512,
                                        1024,
                                        2048,
                                        4096,
                                        8192,
                                        16384,
                                        32768,
                                        65536,
                                        131072,
                                        262144,
                                        524288,
                                        1048576,
                                        2097152,
                                        4194304,
                                        8388608,
                                        16777216,
                                        33554432,
                                        67108864,
                                        134217728,
                                        268435456,
                                        536870912,
                                        1073741824,
                                        2147483648,
                                        4294967296,
                                        8589934592,
                                        17179869184,
                                        34359738368,
                                        68719476736,
                                        137438953472,
                                        274877906944,
                                        549755813888,
                                        1099511627776,
                                        2199023255552,
                                        4398046511104,
                                        8796093022208,
                                        17592186044416,
                                        35184372088832,
                                        70368744177664,
                                        140737488355328,
                                        281474976710656,
                                        562949953421312,
                                        1125899906842624,
                                        2251799813685248,
                                        4503599627370496,
                                        9007199254740992,
                                        18014398509481984,
                                        36028797018963968,
                                        72057594037927936,
                                        144115188075855872,
                                        288230376151711744,
                                        576460752303423488,
                                        1152921504606846976,
                                        2305843009213693952,
                                        4611686018427387904,
                                        9223372036854775808ull
                                    };
        static const std::array<BitBoard,64> knightmask;
        static const std::array<BitBoard,64> kingMask;
        std::array<std::array<BitBoard, 64>, 64> sqBetween{};

        void initSqBetween();

        static const int noSq = -1;
        
        inline static const std::string sqToNotation[64] = {"a1","b1","c1","d1","e1","f1","g1","h1",
                                            "a2","b2","c2","d2","e2","f2","g2","h2",
                                            "a3","b3","c3","d3","e3","f3","g3","h3",
                                            "a4","b4","c4","d4","e4","f4","g4","h4",
                                            "a5","b5","c5","d5","e5","f5","g5","h5",
                                            "a6","b6","c6","d6","e6","f6","g6","h6",
                                            "a7","b7","c7","d7","e7","f7","g7","h7",
                                            "a8","b8","c8","d8","e8","f8","g8","h8"
                                        };


        
        // Fancy magic bitboards: each square owns a dense slice of a shared
        // table, sized for exactly the occupancies its mask allows.
        struct SliderMagic {
            BitBoard mask;
            BitBoard magic;
            const BitBoard* attacks;
            uint32_t shift;
        };
        inline static SliderMagic rookMagics[64]{};
        inline static SliderMagic bishopMagics[64]{};

        std::array<BitBoard, 64> rookMask{};
        std::array<BitBoard, 64> bishopMask{};

        static BitBoard rookAttacks(int sq, BitBoard occupied) {
            const SliderMagic& m = rookMagics[sq];
            return m.attacks[((occupied & m.mask) * m.magic) >> m.shift];
        }

        static BitBoard bishopAttacks(int sq, BitBoard occupied) {
            const SliderMagic& m = bishopMagics[sq];
            return m.attacks[((occupied & m.mask) * m.magic) >> m.shift];
        }

        void initMagicMasks();
        void initMagics(bool isRook, SliderMagic* magics, BitBoard* table);

        BitBoard getRookMagics(int fromSq) {
            return rookAttacks(fromSq, getBitboard(All));
        }

        BitBoard getBishopMagics(int fromSq) {
            return bishopAttacks(fromSq, getBitboard(All));
        }
         
        BitBoard getKnightMask(int square) { return knightmask[square]; };
        BitBoard getKingMask(int square) { return kingMask[square]; };

        inline void addPiece(int sq, BitBoardEnum piece, BitBoardEnum color);
        inline void removePiece(int sq, BitBoardEnum color);

        // Only the bitboards and the mailbox. For unmaking a move, where the
        // hash keys and the NNUE accumulator are restored from history.
        inline void putPieceOnly(int sq, BitBoardEnum piece, BitBoardEnum color) {
            mailBoxBoard[sq] = piece;
            bitBoardArray[All] |= sqBB[sq];
            bitBoardArray[piece] |= sqBB[sq];
            bitBoardArray[color] |= sqBB[sq];
        }
        inline void takePieceOnly(int sq, BitBoardEnum color) {
            bitBoardArray[All] &= ~sqBB[sq];
            bitBoardArray[color] &= ~sqBB[sq];
            bitBoardArray[mailBoxBoard[sq]] &= ~sqBB[sq];
            mailBoxBoard[sq] = All;
        }

        void parseFen(std::string fen);
        std::string boardToString();
        void printBoard();
        static void setBit(BitBoard &board, int bitNr);        
        bool checkBit(BitBoard &board, int bitNr);
        bool checkBit(BitBoardEnum piece, int bitNr);
        static inline int popLsb(BitBoard& board) {
            int lsb = __builtin_ctzll(board);
            board &= board - 1;
            return lsb;
        }
        int countSetBits(BitBoardEnum piece) { return __builtin_popcountll(bitBoardArray[piece]); };
        static int countSetBits(unsigned long long board) { return __builtin_popcountll(board); };
        bool makeMove(Move move);       
        void revertLastMove();
        void makeNullMove();
        void revertNullMove();
        BitBoardEnum getPieceOnSquare(int sq) { return mailBoxBoard[sq]; };


        
        BitBoard southOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard northOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard eastOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard westOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard northEastOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard northWestccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard southEastOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard southWestOccludedMoves(BitBoard pieces, BitBoard empty);
        BitBoard northEastOne(BitBoard pieces);
        BitBoard northWestOne(BitBoard pieces);
        BitBoard southEastOne(BitBoard pieces);
        BitBoard southWestOne(BitBoard pieces);

        BitBoard getBitboard(BitBoardEnum piece) { return bitBoardArray[piece]; };
        BitBoard getBitboard(int piece) { return bitBoardArray[piece]; };
        BitBoard getEnemyBoard() { return sideToMove == White ? bitBoardArray[Black] : bitBoardArray[White]; };
        BitBoard getOwnBoard() { return bitBoardArray[sideToMove]; };
        void changeSideToMove();
        void updateCastlingRights(BitBoardEnum piece, int fromSq, int toSq, bool capture);
        BitBoardEnum getSideToMove() { return sideToMove; };
        BitBoardEnum getOtherSide() { return sideToMove == White ? Black : White; };

        void setEnPassantSq(int sq){enPassantSq = sq;};
        int getEnPassantSq(){return enPassantSq;};
        bool getCastleRightsWK(){return castleWK;};
        bool getCastleRightsWQ(){return castleWQ;};
        bool getCastleRightsBK(){return castleBK;};
        bool getCastleRightsBQ(){return castleBQ;};

        BitBoard getCheckers() { return checkers; };
        BitBoard getPins() {
            if (!pinsValid) calculateSnipersPins();
            return pins;
        };
        BitBoard getSnipers() {
            if (!pinsValid) calculateSnipersPins();
            return snipers;
        };
        BitBoard getThreats() {
            if (!threatsValid) calculateThreats();
            return threats;
        };

        inline bool isCheck() {
            return checkers != 0;
        }

        std::span<HashKeys> getKeyHistory() {
            return keyHistory;
        }

        int getHistoryPly() { return historyPly; }

        uint64_t generateHashKey();
        uint64_t generatePawnHashKey();
        uint64_t getHashKey(){ return hashKey;};

        // The hash key after move, close enough to prefetch the TT entry of
        // the child position. Castling, en passant and castling rights are
        // not accounted for.
        uint64_t estimateKeyAfter(Move move) const {
            const int from = move.from();
            const int to = move.to();
            const BitBoardEnum piece = mailBoxBoard[from];
            const BitBoardEnum captured = mailBoxBoard[to];
            uint64_t key = hashKey ^ zobrist.pieceKeys[piece][from] ^ zobrist.pieceKeys[piece][to]
                ^ zobrist.sideToMoveKey[0] ^ zobrist.sideToMoveKey[1];
            if (captured != All) key ^= zobrist.pieceKeys[captured][to];
            if (enPassantSq != noSq) key ^= zobrist.enPassantKeys[enPassantSq];
            return key;
        }
        // All the keys after move, as close as estimateKeyAfter(). For
        // prefetching what the child position will look up.
        HashKeys estimateKeysAfter(Move move) const {
            const int from = move.from();
            const int to = move.to();
            const BitBoardEnum piece = mailBoxBoard[from];
            const BitBoardEnum captured = mailBoxBoard[to];
            const uint64_t moved = zobrist.pieceKeys[piece][from] ^ zobrist.pieceKeys[piece][to];
            // pieceKeys[All] exists and keyMasks[All] is all zero, so an empty
            // target square changes nothing.
            const uint64_t taken = zobrist.pieceKeys[captured][to];
            const KeyMasks& mm = keyMasks[piece];
            const KeyMasks& mc = keyMasks[captured];
            HashKeys keys;
            keys.hashKey = estimateKeyAfter(move);
            keys.pawnHash = pawnHashKey ^ (moved & mm.pawn) ^ (taken & mc.pawn);
            keys.nonPawnKey[0] = nonPawnKey[0] ^ (moved & mm.nonPawn[0]) ^ (taken & mc.nonPawn[0]);
            keys.nonPawnKey[1] = nonPawnKey[1] ^ (moved & mm.nonPawn[1]) ^ (taken & mc.nonPawn[1]);
            keys.minorPieceKey = minorPieceKey ^ (moved & mm.minor) ^ (taken & mc.minor);
            keys.majorPieceKey = majorPieceKey ^ (moved & mm.major) ^ (taken & mc.major);
            return keys;
        }

        // Which of the partial keys a piece is part of, as all-ones masks.
        struct KeyMasks {
            uint64_t pawn;
            uint64_t nonPawn[2];
            uint64_t minor;
            uint64_t major;
        };
        static constexpr std::array<KeyMasks, 15> keyMasks = [] {
            std::array<KeyMasks, 15> m{};
            for (int pc = 0; pc < 15; pc++) {
                if (pc == White || pc == Black || pc == All) continue;
                const bool black = pc > Black;
                const int type = black ? pc - Black : pc;
                if (type == P) {
                    m[pc].pawn = ~uint64_t(0);
                    continue;
                }
                m[pc].nonPawn[black] = ~uint64_t(0);
                if (type == N || type == B || type == K) m[pc].minor = ~uint64_t(0);
                if (type == R || type == Q || type == K) m[pc].major = ~uint64_t(0);
            }
            return m;
        }();
        uint64_t getPawnHashKey() { return pawnHashKey; }
        uint64_t getNonPawnHashKeyWhite() { return nonPawnKey[0]; }
        uint64_t getNonPawnHashKeyBlack() { return nonPawnKey[1]; }

        HashKeys getCurrentKeys() const {
            return HashKeys{ hashKey, pawnHashKey, { nonPawnKey[0], nonPawnKey[1] }, minorPieceKey, majorPieceKey };
        }


        Zobrist zobrist;

        bool hasPositionRepeated();
        bool hasInsufficientMaterial();

        int getHalfMoveClock() {
            return halfMoveClock;
        }

        int getFullMoveClock() {
            return fullMoveClock;
        }

        int getNonPawnMaterial(BitBoardEnum side);

        int evaluate();

        void loadNetwork(std::string path);

    private:
        void parseFenPosition(char value, int &bitCout);
        void clearBoard();

        void calculateCheckers();
        void calculateSnipersPins();
        BitBoard calculateSnipers(int kingSquare, BitBoardEnum attackerColor);
	    void calculateThreats();

        inline void toggleHashKeys(BitBoardEnum piece, int sq);

        constexpr static int MAXMOVEHISTORY = 1024;
        
        NNUEQ nnue;

        BitBoard checkers = 0;
        BitBoard pins = 0;
        BitBoard snipers = 0;
	    BitBoard threats = 0;
        // pins/snipers and threats are computed on demand.
        bool pinsValid = false;
        bool threatsValid = false;

        MoveUndoInfo moveHistory[MAXMOVEHISTORY];
        HashKeys keyHistory[MAXMOVEHISTORY];

        int historyPly = 0;
        // historyPly right after the last capture or pawn move. Positions
        // before it cannot come back, see hasPositionRepeated().
        int irreversiblePly = 0;

        int halfMoveClock = 0;
        int fullMoveClock = 1;
        
        BitBoardEnum mailBoxBoard[64];
        BitBoard bitBoardArray[15];
        BitBoardEnum sideToMove = White;
        int enPassantSq = noSq;
        bool castleWK = false;
        bool castleWQ = false;
        bool castleBK = false;
        bool castleBQ = false;
        uint64_t hashKey = 0;
        uint64_t pawnHashKey = 0;
        uint64_t nonPawnKey[2] = { 0,0 };
        uint64_t minorPieceKey = 0;
        uint64_t majorPieceKey = 0;

        int gamePhase = 24;
        

        inline static const int fenToBitMapping[64] = { 56,57,58,59,60,61,62,63,
                                                        48,49,50,51,52,53,54,55,
                                                        40,41,42,43,44,45,46,47,
                                                        32,33,34,35,36,37,38,39,
                                                        24,25,26,27,28,29,30,31,
                                                        16,17,18,19,20,21,22,23,
                                                        8, 9,10,11,12,13,14,15,
                                                        0, 1, 2, 3, 4, 5, 6, 7 };
        

        inline static const std::map<char,BitBoardEnum> fenToEnumBoardMap = {{'r', BitBoardEnum::r},
                                                    {'R', BitBoardEnum::R},
                                                    {'n', BitBoardEnum::n},
                                                    {'N', BitBoardEnum::N},
                                                    {'b', BitBoardEnum::b},
                                                    {'B', BitBoardEnum::B},
                                                    {'p', BitBoardEnum::p},
                                                    {'P', BitBoardEnum::P},
                                                    {'q', BitBoardEnum::q},
                                                    {'Q', BitBoardEnum::Q},
                                                    {'k', BitBoardEnum::k},
                                                    {'K', BitBoardEnum::K}};

        


        
        /*
        BitBoard structure
        56 57 58 59 60 61 62 63
        48 49 50 51 52 53 54 55
        40 41 42 43 44 45 46 47
        32 33 34 35 36 37 38 39
        24 25 26 27 28 29 30 31
        16 17 18 19 20 21 22 23
         8  9 10 11 12 13 14 15
         0  1  2  3  4  5  6  7
        */
    
};


#endif
