#include "board.h"
#include <iostream>
#include <string>
#include <array>
#include <random>
#include <cstdlib>
#include <cassert>
#include "largepages.h"
#include <bit>
#include <mutex>

void Board::initSqBetween(){

    for (int sq1 = 0; sq1 < 64; sq1++) {
        for (int sq2 = 0; sq2 < 64; sq2++) {
            BitBoard squares = sqBB[sq1] | sqBB[sq2];


            //Following code is from https://www.chessprogramming.org/Square_Attacked_By#cite_note-5
            const BitBoard m1 = BitBoard(-1);
            const BitBoard a2a7 = BitBoard(0x0001010101010100);
            const BitBoard b2g7 = BitBoard(0x0040201008040200);
            const BitBoard h1b7 = BitBoard(0x0002040810204080); /* Thanks Dustin, g2b7 did not work for c1-a3 */
            BitBoard btwn, line, rank, file;

            btwn = (m1 << sq1) ^ (m1 << sq2);
            file = (sq2 & 7) - (sq1 & 7);
            rank = ((sq2 | 7) - sq1) >> 3;
            line = ((file & 7) - 1) & a2a7; /* a2a7 if same file */
            line += 2 * (((rank & 7) - 1) >> 58); /* b1g1 if same rank */
            line += (((rank - file) & 15) - 1) & b2g7; /* b2g7 if same diagonal */
            line += (((rank + file) & 15) - 1) & h1b7; /* h1b7 if same antidiag */
            line *= btwn & -btwn; /* mul acts like shift by smaller square */
            sqBetween[sq1][sq2] =  line & btwn;   /* return the bits on that line in-between */                              

        }
    }
}

void Board::initMagicMasks() {

    for (int index = 0; index < 64; index++)
    {
        BitBoard mask = 0;

        for (int i = index + 8; i < 56; i += 8) {
            setBit(mask, i);
        }
        for (int i = index - 8; i > 7; i -= 8) {
            setBit(mask, i);
        }

        for (int i = index + 1; i % 8 != 7 && i % 8 != 0; i++) {
            setBit(mask, i);
        }

        for (int i = index - 1; i % 8 != 7 && i % 8 != 0 && i >=0 ; i--) {
            setBit(mask, i);
        }

		rookMask[index] = mask;

        mask = 0;
        for (int i = index + 9; i % 8 != 7 && i % 8 != 0 && i < 56; i += 9) {
            setBit(mask, i);
        }
        for (int i = index - 9; i % 8 != 7 && i % 8 != 0 && i >= 8; i -= 9) {
            setBit(mask, i);
        }
        for (int i = index + 7; i % 8 != 7 && i % 8 != 0 && i <= 55; i += 7) {
            setBit(mask, i);
        }
        for (int i = index - 7; i % 8 != 7 && i % 8 != 0 && i >= 8; i -= 7) {
            setBit(mask, i);
        }
        bishopMask[index] = mask;
    }
}


// Inspired by http://web.archive.org/web/20160314001240/http://www.afewmorelines.com/understanding-magic-bitboards-in-chess-programming/
// Magic numbers for the minimal index size of each square (12 bits and less
// for rooks, 9 and less for bishops). initMagics() checks every one of them
// and searches a new one for a square where it would not work.
static constexpr BitBoard ROOK_MAGICS[64] = {
    0x0080102040008000ULL, 0x0100210040008010ULL, 0x0200102200804008ULL, 0x81000a2100041000ULL,
    0x3480020400080080ULL, 0x6200080200041081ULL, 0x8200010082000804ULL, 0xc08008c300002080ULL,
    0x0201800080400022ULL, 0x0800400020005000ULL, 0x0809004100200010ULL, 0x0000801000080080ULL,
    0x0402800800800402ULL, 0x0981000900040002ULL, 0x0044001004010208ULL, 0x0060800100004080ULL,
    0x008d010020428000ULL, 0x4000908020004000ULL, 0x8c11010040102000ULL, 0x0210010010090321ULL,
    0x000800800a040080ULL, 0x0010808004000200ULL, 0xa424040002019008ULL, 0x00400600084100a4ULL,
    0x0040400080102082ULL, 0x01201001400040a1ULL, 0x2110802200401202ULL, 0x1090010100201008ULL,
    0x0008040080080080ULL, 0x8218a02801401004ULL, 0x0095888400021001ULL, 0x3804144200290084ULL,
    0x5100400026800884ULL, 0x0020005000400021ULL, 0x0000401101002002ULL, 0xc000080080801000ULL,
    0x400c050011000800ULL, 0x00a4800200800400ULL, 0x0101100224000168ULL, 0x0209208042000421ULL,
    0x0000800040008020ULL, 0x0010004020004002ULL, 0x0100200108410010ULL, 0x4040080010008080ULL,
    0x1018000400088080ULL, 0x0002001008020004ULL, 0x0080020001008080ULL, 0x0000851040aa0004ULL,
    0x2280004000200040ULL, 0x0408308102004200ULL, 0x0024402001190100ULL, 0x0010080010008080ULL,
    0x0144040280080080ULL, 0x0202040002008080ULL, 0x0005102122084400ULL, 0x9004111040840200ULL,
    0x4301011180442202ULL, 0x0004804010260106ULL, 0x4048a1104082022aULL, 0x0080200570001901ULL,
    0xc001001088000205ULL, 0x0402000804011002ULL, 0x0001000200008421ULL, 0x0000003400804502ULL
};

static constexpr BitBoard BISHOP_MAGICS[64] = {
    0x8540010a2c010020ULL, 0x00180204040a3010ULL, 0x2011810202000100ULL, 0x0004106200a80008ULL,
    0x0004152001000000ULL, 0x0002080404040800ULL, 0x0402180c24051008ULL, 0x0080250508014020ULL,
    0x0000100428680448ULL, 0x0000200102620344ULL, 0x0408e88801002010ULL, 0x8086484481000000ULL,
    0x10241202111020a3ULL, 0x0080061202200000ULL, 0x0800008804110428ULL, 0xc400020098841000ULL,
    0x0851104044084484ULL, 0x0002000908010410ULL, 0x0020401000802044ULL, 0x0070234802802003ULL,
    0x2204080a80a00000ULL, 0x534d00a210008400ULL, 0x0a9a040101100260ULL, 0x2001080080809000ULL,
    0x0010640040140400ULL, 0x0201600008020400ULL, 0x4414020091180101ULL, 0x0289090008004100ULL,
    0x40810040c4004041ULL, 0x0000810000806002ULL, 0x08880100029c8822ULL, 0x1084820480250400ULL,
    0x0824108480400405ULL, 0x8008014808300218ULL, 0x0004680800050200ULL, 0x0028e00800210810ULL,
    0x2004280200102008ULL, 0x1101420200818802ULL, 0xa0022202002400a0ULL, 0x04a8004888ed0c81ULL,
    0x408104104204249cULL, 0x804480d808002002ULL, 0x0258402411001008ULL, 0x0150006013000800ULL,
    0x102c020202010414ULL, 0x0050200084200500ULL, 0x6220040400508092ULL, 0x0010008a95808900ULL,
    0x0242080404042000ULL, 0x5002010141502000ULL, 0x1800019248080710ULL, 0x0300200104090008ULL,
    0x3808001322020140ULL, 0x0801046004210002ULL, 0x0010840108020110ULL, 0x0011040820802005ULL,
    0x0400841401040200ULL, 0x0a00a08048083410ULL, 0x0002480022091010ULL, 0x0410848100840402ULL,
    0x2086b00030120880ULL, 0x2100044931100081ULL, 0x2800420448008100ULL, 0x0410200101220410ULL
};

void Board::initMagics(bool isRook, SliderMagic* magics, BitBoard* table) {
    std::array<BitBoard, 4096> occupancy{};
    std::array<BitBoard, 4096> attackSet{};
    std::array<int, 4096> epoch{};
    int attempts = 0;

    // Only used if a stored magic fails. Fixed seed, the same result every start.
    std::mt19937_64 rng(isRook ? 0x9E3779B97F4A7C15ULL : 0xD1B54A32D192ED03ULL);

    size_t offset = 0;
    for (int square = 0; square < 64; square++) {
        const BitBoard mask = isRook ? rookMask[square] : bishopMask[square];
        const int bits = std::popcount(mask);
        const uint32_t shift = 64 - bits;

        BitBoard origin = 0;
        setBit(origin, square);

        //Carry-Rippler to enumerate all subsets of mask
        int size = 0;
        BitBoard n = 0;
        do {
            occupancy[size] = n;
            BitBoard moves = 0;
            if (isRook) {
                moves = southOccludedMoves(origin, ~n);
                moves |= northOccludedMoves(origin, ~n);
                moves |= westOccludedMoves(origin, ~n);
                moves |= eastOccludedMoves(origin, ~n);
            }
            else {
                moves = northEastOccludedMoves(origin, ~n);
                moves |= northWestccludedMoves(origin, ~n);
                moves |= southEastOccludedMoves(origin, ~n);
                moves |= southWestOccludedMoves(origin, ~n);
            }
            attackSet[size] = moves;
            n = (n - mask) & mask;
            size++;
        } while (n);

        BitBoard* attacks = table + offset;
        BitBoard magicNumber = isRook ? ROOK_MAGICS[square] : BISHOP_MAGICS[square];
        bool fail = false;
        bool first = true;
        do {
            if (!first) {
                // A magic needs many high bits in mask * magic to spread the index.
                do {
                    magicNumber = rng() & rng() & rng();
                } while (std::popcount((mask * magicNumber) >> 56) < 6);
            }
            first = false;

            attempts++;
            fail = false;
            for (int i = 0; i < size; i++) {
                const uint64_t index = (occupancy[i] * magicNumber) >> shift;
                if (epoch[index] < attempts) {
                    epoch[index] = attempts;
                    attacks[index] = attackSet[i];
                }
                else if (attacks[index] != attackSet[i]) {
                    fail = true;
                    break;
                }
            }
        } while (fail);

        magics[square] = { mask, magicNumber, attacks, shift };
        offset += size_t(1) << bits;
    }
}

static std::array<BitBoard,64> initKingMask(){
    std::array<BitBoard,64> kingMask;
    for(int i =0; i< 64;i++){
        BitBoard piece = 0;
        BitBoard moves = 0;
        
        Board::setBit(piece,i);

        if(!(piece & Board::FileAMask)){
            moves |= piece >> 7 ;
            moves |= piece << 1 ;
            moves |= piece << 9 ;
        }
        

        if(!(piece & Board::FileHMask)){
            moves |= piece >> 9;
            moves |= piece >> 1;
            moves |= piece << 7 ;
        }
        moves |= piece >> 8;
        moves |= piece << 8;

        kingMask[i] = moves;
    }

    return kingMask;
}

static std::array<BitBoard,64> initKnightMask()
{  
    std::array<BitBoard,64> knightmask;
    for(int i =0; i< 64;i++){
        BitBoard piece = 0;
        BitBoard moves = 0;

        
        Board::setBit(piece,i);

        if(!(piece & Board::FileAMask)){
            moves |= piece >> 15;
            moves |= piece << 17;
        }
        if(!(piece & Board::FileABMask)){
            moves |= piece >> 6;
            moves |= piece << 10;
        }

        if(!(piece & Board::FileHMask)){
            moves |= piece >> 17;
            moves |= piece << 15;
        }

        if(!(piece & Board::FileGHMask)){
            moves |= piece >> 10;
            moves |= piece << 6;
        }

        knightmask[i] = moves;
        
    }
    return knightmask;

}

const std::array<BitBoard,64> Board::kingMask = initKingMask();
const std::array<BitBoard,64> Board::knightmask = initKnightMask();

Board::Board(){
    for(int i = 0; i< 15; i++){
        bitBoardArray[i] = 0;
    }

    for (int i = 0; i < 64; i++) {
        mailBoxBoard[i] = All;
    }

    zobrist.initKeys();
    initMagicMasks();
    // The slider tables are the same for every board, fill them once.
    // 102400 rook and 5248 bishop entries.
    static std::once_flag magicsOnce;
    std::call_once(magicsOnce, [this] {
        constexpr size_t ROOK_ENTRIES = 102400;
        constexpr size_t BISHOP_ENTRIES = 5248;
        auto* table = static_cast<BitBoard*>(LargePages::allocate((ROOK_ENTRIES + BISHOP_ENTRIES) * sizeof(BitBoard)));
        initMagics(true, rookMagics, table);
        initMagics(false, bishopMagics, table + ROOK_ENTRIES);
    });
    initSqBetween();

    nnue.loadEmbedded();
}

void Board::loadNetwork(std::string path) {
    nnue.load(path);
}

void Board::clearBoard()
{
    nnue.clear();

    for(int i = 0; i < 15; i++){
        bitBoardArray[i] = 0;
    }
    for (int i = 0; i < 64; i++) {
        mailBoxBoard[i] = All;
    }
    historyPly = 0;
    irreversiblePly = 0;
    halfMoveClock = 0;

    hashKey = 0;
    pawnHashKey = 0;
    nonPawnKey[0] = 0;
    nonPawnKey[1] = 0;
    minorPieceKey = 0;
    majorPieceKey = 0;

    sideToMove = White;
    enPassantSq = noSq;
    castleWK = false;
    castleWQ = false;
    castleBK = false;
    castleBQ = false;
}

void Board::toggleHashKeys(BitBoardEnum piece, int sq) {
    BitBoard key = zobrist.pieceKeys[piece][sq];
    bool stm = piece > Black;                       
    BitBoardEnum type = stm ? BitBoardEnum(piece - Black) : piece;
    if (type == P) return;
    nonPawnKey[stm] ^= key;
    if (type == N || type == B || type == K) minorPieceKey ^= key;
    if (type == R || type == Q || type == K) majorPieceKey ^= key;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void Board::addPiece(int sq, BitBoardEnum piece, BitBoardEnum color)
{
    assert(piece != All);
    nnue.addPiece(piece, sq);
    toggleHashKeys(piece, sq);

    mailBoxBoard[sq] = piece;
    bitBoardArray[All] |= sqBB[sq];
    bitBoardArray[piece] |= sqBB[sq];
    bitBoardArray[color] |= sqBB[sq];
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void Board::removePiece(int sq, BitBoardEnum color)
{

    assert(mailBoxBoard[sq] != All);
    nnue.removePiece(mailBoxBoard[sq], sq);
    toggleHashKeys(mailBoxBoard[sq], sq);

    bitBoardArray[All] &= ~sqBB[sq];
    bitBoardArray[color] &= ~sqBB[sq];
    bitBoardArray[mailBoxBoard[sq]] &= ~sqBB[sq];
    mailBoxBoard[sq] = All;

}

bool Board::hasPositionRepeated() {
    int moveCounter = 0;

    // Every move and null move flips the side to move, and the side to move
    // is part of the key, so only every second earlier position can match.
    // Nothing from before the last capture or pawn move can match either.
    for (int i = historyPly-2; i >= irreversiblePly; i -= 2) {

         
        if (keyHistory[i].hashKey == hashKey) {
            moveCounter++;
            if (moveCounter > 1) {
                return true;
            }
        }
    }

    return false;
}

bool Board::hasInsufficientMaterial() {
    bool qrp = getBitboard(Q) != 0 || getBitboard(q) || getBitboard(R) || getBitboard(r) || getBitboard(P) || getBitboard(p);
    if (qrp) {
        //  There is either a queen, rook or pawn
        return false;
    }

    int whiteKnight = countSetBits(getBitboard(N));
    int blackKnight = countSetBits(getBitboard(n));
    int whiteBishops = countSetBits(getBitboard(B));
    int blackBishops = countSetBits(getBitboard(b));

    // King vs King
    bool kk = !getBitboard(B) && !getBitboard(b) && !getBitboard(N) && !getBitboard(n);
    bool kbk = whiteBishops == 1 && blackBishops == 0 && whiteKnight == 0 && blackKnight == 0;
    bool kkb = whiteBishops == 0 && blackBishops == 1 && whiteKnight == 0 && blackKnight == 0;
    bool knk = whiteBishops == 0 && blackBishops == 0 && whiteKnight == 1 && blackKnight == 0;
    bool kkn = whiteBishops == 0 && blackBishops == 0 && whiteKnight == 0 && blackKnight == 1;
    bool kbkb = whiteBishops == 1 && blackBishops == 1 && whiteKnight == 0 && blackKnight == 0;

    bool sameColorkbkb = false;

    if (kbkb) {
        BitBoard wB = getBitboard(B);
        BitBoard bB = getBitboard(b);
        int whiteBishopSq = popLsb(wB);
        int blackBishopSq = popLsb(bB);
        // If same color square this is insufficient material
        sameColorkbkb = whiteBishopSq % 2 == blackBishopSq % 2;
    }
    if (kk || kbk || kkb || knk || kkn || (kbkb && sameColorkbkb)) {
        return true;
    }
    return false;

}

void Board::calculateSnipersPins() {
    BitBoard king = getBitboard(K + getSideToMove());
    int kingSquare = Board::popLsb(king);
    snipers = calculateSnipers(kingSquare, getOtherSide());
    BitBoard sniperCopy = snipers;

    pins = 0;
    BitBoard potentialPinned = 0;


    while (sniperCopy) {
        int sniperSquare = Board::popLsb(sniperCopy);
        potentialPinned = sqBetween[kingSquare][sniperSquare] & getBitboard(All);
        if (countSetBits(potentialPinned) == 1) {
            pins |= potentialPinned & getBitboard(getSideToMove());
        }
    }
    pinsValid = true;
}

void Board::calculateCheckers() {
    BitBoard king = getBitboard(K + getSideToMove());
    BitBoard kingCopy = king;
    int kingSquare = Board::popLsb(kingCopy);

    //  Finding pieces giving check to the current side to move
    checkers = 0;

    checkers |= rookAttacks(kingSquare, getBitboard(All)) & (getBitboard(Q + getOtherSide()) | getBitboard(R + getOtherSide()));
    checkers |= bishopAttacks(kingSquare, getBitboard(All)) & (getBitboard(Q + getOtherSide()) | getBitboard(B + getOtherSide()));

    checkers |= getKnightMask(kingSquare) & getBitboard(N + getOtherSide());


    if (getSideToMove() == White) {

        checkers |= ((king & ~FileHMask) << 7) & getBitboard(P + getOtherSide());
        checkers |= ((king & ~FileAMask) << 9) & getBitboard(P + getOtherSide());
    }
    else {
        checkers |= ((king & ~FileAMask) >> 7) & getBitboard(P + getOtherSide());
        checkers |= ((king & ~FileHMask) >> 9) & getBitboard(P + getOtherSide());
    }
}

void Board::parseFen(std::string fen){
    clearBoard();
    int count = 0;
    int state = 0;
    for(std::string::size_type i = 0; i < fen.size(); ++i) {

        if (count > 64) {
            std::cout << "How did this happen " << fen << std::endl;
        }


        if(fen[i] == ' '){
            state++;
        }

        switch (state)
        {
        case 0:
            parseFenPosition(fen[i], count);
            break;
        case 1:
            if(fen[i] == 'w'){
                sideToMove = White;
            } else {
                sideToMove = Black;
            }
            break;
        case 2:
            if(fen[i] == 'K'){ castleWK = true;}
            if(fen[i] == 'Q'){ castleWQ = true;}
            if(fen[i] == 'k'){ castleBK = true;}
            if(fen[i] == 'q'){ castleBQ = true;}
            break;
        case 3:
        {
            std::string enpassant = fen.substr(i, 2);
            for (int x = 0; x < 64; x++) {
                if (enpassant == sqToNotation[x]) {
                    enPassantSq = x;
                }
            }
            break;
        }
        case 4:
        {
            if (fen.size() > i + 3) {
                //Half move clock
                std::string halfString = "";
                halfString += fen[i];

            
                if (fen[i + 1] != ' ') {
                    halfString += fen[i + 1];
                    i++;
                }
                if (fen[i + 1] != ' ') {
                    halfString += fen[i + 1];
                    i++;
                }

                i++;

                std::string fullmoveString = "";
                fullmoveString += fen[i];

                //Double for double digit positions
                if (fen[i + 1] != ' ') {
                    fullmoveString += fen[i + 1];
                    i++;
                }
                if (fen[i + 1] != ' ') {
                    fullmoveString += fen[i + 1];
                    i++;
                }

                halfMoveClock = std::stoi(halfString);
                fullMoveClock = std::stoi(fullmoveString);
            }





            break;
        }
        case 5:
            //This is the move counter
        default:
            break;
        }
    }

    hashKey = generateHashKey();
    pawnHashKey = generatePawnHashKey();
    historyPly = 0;
    irreversiblePly = 0;
    calculateCheckers();
    calculateSnipersPins();
    calculateThreats();
}

BitBoard Board::generatePawnHashKey() {
    BitBoard whitePawns = getBitboard(P);
    BitBoard blackPawns = getBitboard(p);
    BitBoard key = 0;
    int sq = 0;
    while (whitePawns != 0) {
        sq = popLsb(whitePawns);
        key ^= zobrist.pieceKeys[P][sq];
    }
    while (blackPawns != 0) {
        sq = popLsb(blackPawns);
        key ^= zobrist.pieceKeys[p][sq];
    }
    return key;
}

BitBoard Board::generateHashKey(){
    BitBoard key = 0;

    for (int pieceValue = BitBoardEnum::R; pieceValue != BitBoardEnum::All; pieceValue++ ){
        if(pieceValue != BitBoardEnum::All && pieceValue != BitBoardEnum::White && pieceValue != BitBoardEnum::Black){
            BitBoardEnum pieceEnum = static_cast<BitBoardEnum>(pieceValue);
            BitBoard pieceBoard = getBitboard(pieceEnum);

            int sq = 0;
            while(pieceBoard != 0){
                sq = popLsb(pieceBoard);
                key ^= zobrist.pieceKeys[pieceEnum][sq];
            }
        }
    }

    key ^= sideToMove;

    if(getCastleRightsWK()){
        key ^= zobrist.castlingRightsKeys[0];
    }
    if(getCastleRightsWQ()){
        key ^= zobrist.castlingRightsKeys[1];
    }
    if(getCastleRightsBK()){
        key ^= zobrist.castlingRightsKeys[2];
    }
    if(getCastleRightsBQ()){
        key ^= zobrist.castlingRightsKeys[3];
    }

    if(getEnPassantSq() != noSq){
        key ^= zobrist.enPassantKeys[getEnPassantSq()];
    }
    return key;
}



BitBoard Board::calculateSnipers(int kingSquare, BitBoardEnum attackerColor)
{
    BitBoard snipers = 0;

    // Rook and Queen
    BitBoard boardQR = rookAttacks(kingSquare, bitBoardArray[attackerColor]) & (bitBoardArray[Q+attackerColor] | bitBoardArray[R+attackerColor]);


    // For bishop and queen
    BitBoard boardQB = bishopAttacks(kingSquare, bitBoardArray[attackerColor]) & (bitBoardArray[Q + attackerColor] | bitBoardArray[B + attackerColor]);

    return (boardQB | boardQR);

}

BitBoard Board::southOccludedMoves(BitBoard pieces, BitBoard empty)
{
   BitBoard flood = 0;
   while (pieces) {
      flood |= pieces;
      pieces = (pieces >> 8) & empty;
   }
   return (flood >> 8);
}

BitBoard Board::northOccludedMoves(BitBoard pieces, BitBoard empty)
{
   BitBoard flood = 0;
   while (pieces) {
      flood |= pieces;
      pieces = (pieces << 8) & empty;
   }
   return (flood << 8);
}

BitBoard Board::eastOccludedMoves(BitBoard pieces, BitBoard empty)
{
    BitBoard flood = 0;
    empty &= ~Board::FileAMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces >> 1) & empty;
    }
    return (flood >> 1) & ~Board::FileAMask;
}

BitBoard Board::westOccludedMoves(BitBoard pieces, BitBoard empty)
{
   BitBoard flood = 0;
    empty &= ~Board::FileHMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces << 1) & empty;
    }
    return (flood << 1) & ~Board::FileHMask;
}

BitBoard Board::northEastOccludedMoves(BitBoard pieces, BitBoard empty)
{
    BitBoard flood = 0;
    empty &= ~Board::FileAMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces >> 9) & empty;
    }
    return (flood >> 9) & ~Board::FileAMask;
}

BitBoard Board::northWestccludedMoves(BitBoard pieces, BitBoard empty)
{
    BitBoard flood = 0;
    empty &= ~Board::FileHMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces >> 7) & empty;
    }
    return (flood >> 7) & ~Board::FileHMask;
}

BitBoard Board::southEastOccludedMoves(BitBoard pieces, BitBoard empty)
{
    BitBoard flood = 0;
    empty &= ~Board::FileAMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces << 7) & empty;
    }
    return (flood << 7) & ~Board::FileAMask;
}

BitBoard Board::southWestOccludedMoves(BitBoard pieces, BitBoard empty)
{
    BitBoard flood = 0;
    empty &= ~Board::FileHMask;
    while(pieces){
        flood |= pieces;
        pieces = (pieces << 9) & empty;
    }
    return (flood << 9) & ~Board::FileHMask;
}

BitBoard Board::northEastOne(BitBoard pieces)
{
    return (pieces >> 9) & ~Board::FileAMask;
}

BitBoard Board::northWestOne(BitBoard pieces)
{
    return (pieces >> 7) & ~Board::FileHMask;
}

BitBoard Board::southEastOne(BitBoard pieces)
{
    return (pieces << 7) & ~Board::FileAMask;
}

BitBoard Board::southWestOne(BitBoard pieces)
{
    return (pieces << 9) & ~Board::FileHMask;
}

void Board::changeSideToMove()
{    
    if(sideToMove == BitBoardEnum::White){
        hashKey ^= zobrist.sideToMoveKey[0];
        sideToMove = BitBoardEnum::Black;
        hashKey ^= zobrist.sideToMoveKey[1];
    } else {
        hashKey ^= zobrist.sideToMoveKey[1];
        sideToMove = BitBoardEnum::White;
        fullMoveClock++;
        hashKey ^= zobrist.sideToMoveKey[0];
    }
}

void Board::parseFenPosition(char value, int &count)
{
    assert(count < 64);

    int bitNr = fenToBitMapping[count];

    if(isdigit(value)){
        int increment = value - '0';
        count+= increment;
    } else { 

        if (fenToEnumBoardMap.find(value) != fenToEnumBoardMap.end()){
            BitBoardEnum color;
            if (islower(value)) {
                color = Black;
            }
            else {
                color = White;
            }
            
            addPiece(bitNr, fenToEnumBoardMap.at(value), color);
            
            count++;
        } else if(value == '/'){

        }
    }
}

void Board::setBit(BitBoard &board, int bitNr)
{
    board |= 1ULL << bitNr;
}

bool Board::checkBit(BitBoard &board, int bitNr)
{
    return (board >> bitNr) & 1U;
}

bool Board::checkBit(BitBoardEnum piece, int bitNr)
{
    BitBoard board = bitBoardArray[piece];
    return (board >> bitNr) & 1U;    
}



// Clears the castling rights a king or rook move, or a capture on a rook's
// home square, takes away.
void Board::updateCastlingRights(BitBoardEnum piece, int fromSq, int toSq, bool capture) {
    //TODO Castline status overly complex
    //Update castling rights
    if(piece == K){
        if(castleWK){
            hashKey ^= zobrist.castlingRightsKeys[0];
            castleWK = false;
        }
        if(castleWQ){
            hashKey ^= zobrist.castlingRightsKeys[1];
            castleWQ = false;
        }
        
        
    }

    if(piece == k){
        if(castleBK){
            hashKey ^= zobrist.castlingRightsKeys[2];
            castleBK = false;
        }
        if(castleBQ){
            hashKey ^= zobrist.castlingRightsKeys[3];
            castleBQ = false;
        }
    }


    if(piece == R){
        if(fromSq == 0){
            if(castleWQ){
                hashKey ^= zobrist.castlingRightsKeys[1];
                castleWQ = false;
            }   
            castleWQ = false;
        } else if(fromSq == 7) {
            if(castleWK){
                hashKey ^= zobrist.castlingRightsKeys[0];
                castleWK = false;
            }
        }
    } else if( piece == r){
        if(fromSq == 56){            
            if(castleBQ){
                hashKey ^= zobrist.castlingRightsKeys[3];
                castleBQ = false;
            }            
        } else if( fromSq== 63){
            if(castleBK){
                hashKey ^= zobrist.castlingRightsKeys[2];
                castleBK = false;
            }
        }
    }



    if(toSq == 0 && capture){
        if(castleWQ){
            hashKey ^= zobrist.castlingRightsKeys[1];
            castleWQ = false;
        }
    }

    if(toSq == 7 && capture){
        if(castleWK){
            hashKey ^= zobrist.castlingRightsKeys[0];
            castleWK = false;
        }
    }

    if(toSq == 56 && capture){
        if(castleBQ){
            hashKey ^= zobrist.castlingRightsKeys[3];
            castleBQ = false;
        }
    }

    if(toSq == 63 && capture){
        if(castleBK){
            hashKey ^= zobrist.castlingRightsKeys[2];
            castleBK = false;
        }
    }
}

bool Board::makeMove(Move move) {

    assert(historyPly < MAXMOVEHISTORY);
    MoveUndoInfo *histMove = &moveHistory[historyPly];
    
    histMove->halfMoveClock = halfMoveClock;
    histMove->irreversiblePly = static_cast<int16_t>(irreversiblePly);
    histMove->fullMoveClock = fullMoveClock;
    histMove->sideToMove = static_cast<uint8_t>(sideToMove);
    histMove->enPassantSqCopy = enPassantSq;
    histMove->castleMask = (castleWK ? 1 : 0) | (castleWQ ? 2 : 0) | (castleBK ? 4 : 0) | (castleBQ ? 8 : 0);
    histMove->move = move;
    histMove->checkers = checkers;
    histMove->pins = pins;
    histMove->snipers = snipers;
    histMove->threats = threats;
    histMove->pinsValid = pinsValid;
    histMove->threatsValid = threatsValid;

    HashKeys* hashKeys = &keyHistory[historyPly];
    hashKeys->hashKey = hashKey;
    hashKeys->pawnHash = pawnHashKey;
    hashKeys->nonPawnKey[0] = nonPawnKey[0];
    hashKeys->nonPawnKey[1] = nonPawnKey[1];
    hashKeys->minorPieceKey = minorPieceKey;
    hashKeys->majorPieceKey = majorPieceKey;

    historyPly++;

    int toSq = move.to();
    int fromSq = move.from();
    BitBoardEnum piece = mailBoxBoard[fromSq];
    BitBoardEnum capturedPiece = mailBoxBoard[toSq];

    histMove->movedPiece = static_cast<uint8_t>(piece);
    histMove->capturedPiece = static_cast<uint8_t>(capturedPiece);

    nnue.beginMove();

    MoveType moveType = move.getMoveType();

    if (moveType == NORMAL) {
        // The common case, the same updates as the general code below, in
        // the same order where the order matters (the NNUE deltas).
        const BitBoardEnum us = sideToMove;
        const BitBoardEnum them = (us == White) ? Black : White;
        const BitBoard fromBB = sqBB[fromSq];
        const BitBoard toBB = sqBB[toSq];
        const BitBoard fromTo = fromBB | toBB;
        const bool capture = capturedPiece != All;
        const bool isPawn = (piece == P + us);

        halfMoveClock++;

        nnue.recordPlainMove(piece, fromSq, toSq, capturedPiece);

        if (capture) {
            toggleHashKeys(capturedPiece, toSq);
            bitBoardArray[them] ^= toBB;
            bitBoardArray[capturedPiece] ^= toBB;
            bitBoardArray[All] ^= fromBB;
            hashKey ^= zobrist.pieceKeys[capturedPiece][toSq];
            if (capturedPiece == P || capturedPiece == p) {
                pawnHashKey ^= zobrist.pieceKeys[capturedPiece][toSq];
            }
            halfMoveClock = 0;
            irreversiblePly = historyPly;
        }
        else {
            bitBoardArray[All] ^= fromTo;
        }

        bitBoardArray[piece] ^= fromTo;
        bitBoardArray[us] ^= fromTo;
        mailBoxBoard[toSq] = piece;
        mailBoxBoard[fromSq] = All;

        const BitBoard moveKey = zobrist.pieceKeys[piece][fromSq] ^ zobrist.pieceKeys[piece][toSq];
        hashKey ^= moveKey;
        // toggleHashKeys() for the piece leaving fromSq and landing on toSq.
        if (!isPawn) {
            const BitBoardEnum type = BitBoardEnum(piece - us);
            nonPawnKey[us == Black] ^= moveKey;
            if (type == N || type == B || type == K) minorPieceKey ^= moveKey;
            if (type == R || type == Q || type == K) majorPieceKey ^= moveKey;
        }

        if (enPassantSq != noSq) {
            hashKey ^= zobrist.enPassantKeys[enPassantSq];
        }
        enPassantSq = noSq;

        if (isPawn) {
            pawnHashKey ^= moveKey;
            halfMoveClock = 0;
            irreversiblePly = historyPly;
            if (std::abs(fromSq - toSq) == 16) {
                enPassantSq = (us == White) ? toSq - 8 : toSq + 8;
                hashKey ^= zobrist.enPassantKeys[enPassantSq];
            }
        }

        if (castleWK | castleWQ | castleBK | castleBQ) {
            updateCastlingRights(piece, fromSq, toSq, capture);
        }

        nnue.endMove();
        changeSideToMove();
        calculateCheckers();
        pinsValid = false;
        threatsValid = false;
        return true;
    }
    bool enpassant = (moveType == EN_PASSANT);
    bool capture = (capturedPiece != All) || enpassant;
    bool isPawn = (piece == p || piece == P);
    bool doublePush = isPawn && std::abs(fromSq - toSq) == 16;
    halfMoveClock++;


    BitBoardEnum otherSide = BitBoardEnum::White;
    int enpassantModifier = -8;
    if(sideToMove == White){
        otherSide = Black;
        enpassantModifier = 8;
    }

    if (capture) {
        if (enpassant) {
            capturedPiece = mailBoxBoard[toSq - enpassantModifier];
            removePiece(toSq - enpassantModifier, otherSide);
            hashKey ^= zobrist.pieceKeys[otherSide + P][toSq - enpassantModifier];
            pawnHashKey ^= zobrist.pieceKeys[otherSide + P][toSq - enpassantModifier];
        }
        else {
            capturedPiece = mailBoxBoard[toSq];
            removePiece(toSq, otherSide);
            hashKey ^= zobrist.pieceKeys[capturedPiece][toSq];
            if (capturedPiece == P || capturedPiece == p) {
                pawnHashKey ^= zobrist.pieceKeys[capturedPiece][toSq];
            }
        }
        // Capture resets halfmoveclock
        halfMoveClock = 0;
        irreversiblePly = historyPly;
    }

    // Pop and set bits in piece and all board
    addPiece(toSq, piece, sideToMove);
    removePiece(fromSq, sideToMove);

    hashKey ^= zobrist.pieceKeys[piece][fromSq];
    hashKey ^= zobrist.pieceKeys[piece][toSq];

    if (isPawn) {
        pawnHashKey ^= zobrist.pieceKeys[piece][fromSq];
        pawnHashKey ^= zobrist.pieceKeys[piece][toSq];
    }

    // Reset halfmoveclock if there is a pawn move
    if (piece == P + sideToMove) {
        halfMoveClock = 0;
        irreversiblePly = historyPly;
    }

    if (doublePush) {
        // Remove the previous enpassantSquare
        if (enPassantSq != noSq) {
            hashKey ^= zobrist.enPassantKeys[enPassantSq];
        }
        enPassantSq = toSq - enpassantModifier;
        hashKey ^= zobrist.enPassantKeys[enPassantSq];

    }
    else {
        if (enPassantSq != noSq) {
            hashKey ^= zobrist.enPassantKeys[enPassantSq];
        }
        enPassantSq = noSq;
    }

    if(sideToMove == BitBoardEnum::White){

        if(moveType == MoveType::CASTLING){
            if(toSq == 2){

                removePiece(0,White);
                addPiece(3, R, White);

                hashKey ^= zobrist.pieceKeys[R][0];
                hashKey ^= zobrist.pieceKeys[R][3];
            } else {
                removePiece(7, White);
                addPiece(5, R, White);
                
                hashKey ^= zobrist.pieceKeys[R][7];
                hashKey ^= zobrist.pieceKeys[R][5];
            }
        }

    } else {

        if(moveType == MoveType::CASTLING){
            if(toSq == 58) {
                removePiece(56, Black);
                addPiece(59, r, Black);

                hashKey ^= zobrist.pieceKeys[r][56];
                hashKey ^= zobrist.pieceKeys[r][59];

            } else {
                removePiece(63, Black);
                addPiece(61, r, Black);
                
                hashKey ^= zobrist.pieceKeys[r][63];
                hashKey ^= zobrist.pieceKeys[r][61];

            }
        }
    }   

    if(moveType == MoveType::PROMOTION){  
        BitBoardEnum promotionPiece = move.getPromotionType(sideToMove);
        hashKey ^= zobrist.pieceKeys[piece][toSq];
        hashKey ^= zobrist.pieceKeys[promotionPiece][toSq];
        pawnHashKey ^= zobrist.pieceKeys[piece][toSq];
        removePiece(toSq,sideToMove);
        addPiece(toSq, promotionPiece, sideToMove);

    }

    updateCastlingRights(piece, fromSq, toSq, capture);

    nnue.endMove();

    changeSideToMove();

    // Pins and threats are worked out when first asked for, many positions
    // are left before that.
    calculateCheckers();
    pinsValid = false;
    threatsValid = false;

    return true;
}

void Board::revertLastMove()
{
    historyPly--;
    MoveUndoInfo *info = &moveHistory[historyPly];

    sideToMove = static_cast<BitBoardEnum>(info->sideToMove);
    halfMoveClock = info->halfMoveClock;
    irreversiblePly = info->irreversiblePly;
    fullMoveClock = info->fullMoveClock;
    enPassantSq = info->enPassantSqCopy;
    checkers = info->checkers;
    snipers = info->snipers;
    pins = info->pins;
    threats = info->threats;
    pinsValid = info->pinsValid;
    threatsValid = info->threatsValid;

    castleWK = (info->castleMask & 1) != 0;
    castleWQ = (info->castleMask & 2) != 0;
    castleBK = (info->castleMask & 4) != 0;
    castleBQ = (info->castleMask & 8) != 0;

    MoveType moveType = info->move.getMoveType();

    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(info->movedPiece);
    BitBoardEnum capturedPiece = static_cast<BitBoardEnum>(info->capturedPiece);

    // The accumulator from before the move is still on the stack and the
    // hash keys are restored from history below, so the piece changes only
    // have to restore the board itself.
    nnue.undoMove();

    if (moveType == NORMAL) {
        // The reverse of the fast path in makeMove().
        const int fromSq = info->move.from();
        const int toSq = info->move.to();
        const BitBoard fromBB = sqBB[fromSq];
        const BitBoard toBB = sqBB[toSq];
        const BitBoard fromTo = fromBB | toBB;
        bitBoardArray[movedPiece] ^= fromTo;
        bitBoardArray[sideToMove] ^= fromTo;
        mailBoxBoard[fromSq] = movedPiece;
        if (capturedPiece != All) {
            const BitBoardEnum them = (sideToMove == White) ? Black : White;
            mailBoxBoard[toSq] = capturedPiece;
            bitBoardArray[capturedPiece] ^= toBB;
            bitBoardArray[them] ^= toBB;
            bitBoardArray[All] ^= fromBB;
        }
        else {
            mailBoxBoard[toSq] = All;
            bitBoardArray[All] ^= fromTo;
        }
    }
    else {

        if (info->move.getMoveType() == CASTLING) {
            if (sideToMove == White) {
                if (info->move.to() == 2) {
                    takePieceOnly(3, White);
                    putPieceOnly(0, R, White);
                }
                else {
                    takePieceOnly(5, White);
                    putPieceOnly(7, R, White);
                }
            }
            else {
                if (info->move.to() == 58) {
                    takePieceOnly(59, Black);
                    putPieceOnly(56, r, Black);
                }
                else {
                    takePieceOnly(61, Black);
                    putPieceOnly(63, r, Black);
                }
            }
        }

        if (info->move.getMoveType() == PROMOTION) {
            takePieceOnly(info->move.to(), sideToMove);
            putPieceOnly(info->move.from(), static_cast<BitBoardEnum>(P + sideToMove), sideToMove);
        }
        else {
            takePieceOnly(info->move.to(), sideToMove);
            putPieceOnly(info->move.from(), movedPiece, sideToMove);
        }

        if (info->move.getMoveType() == EN_PASSANT) {
            int enpassantModifier = -8;
            if (sideToMove == White) {
                enpassantModifier = 8;
            }
            putPieceOnly(info->move.to() - enpassantModifier, static_cast<BitBoardEnum>(P + getOtherSide()), getOtherSide());

        }

        if (capturedPiece != All) {     
            putPieceOnly(info->move.to(), capturedPiece, getOtherSide());
        }
    }

    HashKeys* haskKeys = &keyHistory[historyPly];

    hashKey = haskKeys->hashKey;
    pawnHashKey = haskKeys->pawnHash;
    nonPawnKey[0] = haskKeys->nonPawnKey[0];
    nonPawnKey[1] = haskKeys->nonPawnKey[1];
    minorPieceKey = haskKeys->minorPieceKey;
    majorPieceKey = haskKeys->majorPieceKey;
}

void Board::makeNullMove() {
    MoveUndoInfo* histMove = &moveHistory[historyPly];

    histMove->halfMoveClock = halfMoveClock;
    histMove->sideToMove = static_cast<uint8_t>(sideToMove);
    histMove->enPassantSqCopy = enPassantSq;
    histMove->castleMask = (castleWK ? 1 : 0) | (castleWQ ? 2 : 0) | (castleBK ? 4 : 0) | (castleBQ ? 8 : 0);
    histMove->checkers = checkers;
    histMove->pins = pins;
    histMove->snipers = snipers;
    histMove->threats = threats;
    histMove->pinsValid = pinsValid;
    histMove->threatsValid = threatsValid;
    
    HashKeys* hashKeys = &keyHistory[historyPly];
    hashKeys->hashKey = hashKey;
    hashKeys->pawnHash = pawnHashKey;
    hashKeys->nonPawnKey[0] = nonPawnKey[0];
    hashKeys->nonPawnKey[1] = nonPawnKey[1];
    hashKeys->minorPieceKey = minorPieceKey;
    hashKeys->majorPieceKey = majorPieceKey;


    if (enPassantSq != noSq) {
        hashKey ^= zobrist.enPassantKeys[enPassantSq];
    }

    enPassantSq = noSq;

    historyPly++;
    changeSideToMove();
    // Pins and threats are worked out when first asked for, many positions
    // are left before that.
    calculateCheckers();
    pinsValid = false;
    threatsValid = false;
}

void Board::revertNullMove() {
    historyPly--;
    MoveUndoInfo* info = &moveHistory[historyPly];

    sideToMove = static_cast<BitBoardEnum>(info->sideToMove);
    halfMoveClock = info->halfMoveClock;
    enPassantSq = info->enPassantSqCopy;

    castleWK = (info->castleMask & 1) != 0;
    castleWQ = (info->castleMask & 2) != 0;
    castleBK = (info->castleMask & 4) != 0;
    castleBQ = (info->castleMask & 8) != 0;
    checkers = info->checkers;
    snipers = info->snipers;
    pins = info->pins;
    threats = info->threats;
    pinsValid = info->pinsValid;
    threatsValid = info->threatsValid;

    HashKeys* haskKeys = &keyHistory[historyPly];

    hashKey = haskKeys->hashKey;
    pawnHashKey = haskKeys->pawnHash;
    nonPawnKey[0] = haskKeys->nonPawnKey[0];
    nonPawnKey[1] = haskKeys->nonPawnKey[1];
    minorPieceKey = haskKeys->minorPieceKey;
    majorPieceKey = haskKeys->majorPieceKey;
}

void Board::calculateThreats(){
    threatsValid = true;
    threats = 0; 
    BitBoardEnum attacker = getOtherSide();
    BitBoard queenRooks = bitBoardArray[Q+attacker] | bitBoardArray[R+attacker];
    BitBoard queenBishops = bitBoardArray[Q+attacker] | bitBoardArray[B+attacker];
    BitBoard knights = bitBoardArray[N+attacker];
    BitBoard king = bitBoardArray[K+attacker];

    
    int knightSquare = 0;
    while(knights != 0){
        knightSquare = popLsb(knights);
        threats |= knightmask[knightSquare];
    }

    threats |= kingMask[popLsb(king)];
    
    int queenRookSquare = 0;
    while (queenRooks != 0) {
        queenRookSquare = popLsb(queenRooks);
        threats |= getRookMagics(queenRookSquare);
    }

    int queenBishopSquare = 0;
    while (queenBishops != 0) {
        queenBishopSquare = popLsb(queenBishops);
        threats |= getBishopMagics(queenBishopSquare);
    }

    if(attacker == BitBoardEnum::Black){
        threats |= northWestOne(bitBoardArray[p]) | northEastOne(bitBoardArray[p]);         

    } else {
        threats |= southEastOne(bitBoardArray[P]) | southWestOne(bitBoardArray[P]); 
    }

}

int Board::getNonPawnMaterial(BitBoardEnum color) {
    int count = countSetBits(bitBoardArray[N + color]);
    count += countSetBits(bitBoardArray[B + color]);
    count += countSetBits(bitBoardArray[R + color]);
    count += countSetBits(bitBoardArray[Q + color]);
    return count;
}

int Board::evaluate() {
    return nnue.forward(getSideToMove());
}

std::string Board::boardToString() {
    char cells[64];
    for (int i = 0; i < 64; i++) {
        cells[i] = '*';
        if      (checkBit(BitBoardEnum::R, i)) cells[i] = 'R';
        else if (checkBit(BitBoardEnum::r, i)) cells[i] = 'r';
        else if (checkBit(BitBoardEnum::N, i)) cells[i] = 'N';
        else if (checkBit(BitBoardEnum::n, i)) cells[i] = 'n';
        else if (checkBit(BitBoardEnum::B, i)) cells[i] = 'B';
        else if (checkBit(BitBoardEnum::b, i)) cells[i] = 'b';
        else if (checkBit(BitBoardEnum::Q, i)) cells[i] = 'Q';
        else if (checkBit(BitBoardEnum::q, i)) cells[i] = 'q';
        else if (checkBit(BitBoardEnum::K, i)) cells[i] = 'K';
        else if (checkBit(BitBoardEnum::k, i)) cells[i] = 'k';
        else if (checkBit(BitBoardEnum::P, i)) cells[i] = 'P';
        else if (checkBit(BitBoardEnum::p, i)) cells[i] = 'p';
    }
    std::string result;
    for (int i = 7; i >= 0; i--) {
        int startSquare = 8 * i;
        for (int x = 0; x < 8; x++) {
            result += cells[startSquare + x];
            result += ' ';
        }
        result += '\n';
    }
    result += '\n';
    return result;
}

void Board::printBoard(){
    std::cout << boardToString() << std::endl;
}