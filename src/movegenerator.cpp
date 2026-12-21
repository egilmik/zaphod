#include "movegenerator.h"
#include <iostream>
#include <algorithm>
#include "see.h"
#include <cassert>
#include "tools/fentools.h"

void MoveGenerator::generateMoves(Board &board,MoveList &moveList)
{
    MoveGenerator gen;
    History hist;
    gen.init(board, Move{}, false, &hist, nullptr);
    
    Move move;
    while((move = gen.next())){
        moveList.moves[moveList.counter++] = move;
    }
    moveList.checkers = board.getCheckers();
}

void MoveGenerator::init(Board& b, Move tt, bool onlyCaptures, History *hist, History::ContSlice* const* cont) {
    currentStage = TT_MOVE;
    noisyIdx = 0;
    quietIdx = 0;
    noisyCount = 0;
    quietCount = 0;
    ttMoveFound = false;
    board = &b;
    onlyNoisy = onlyCaptures;
    history = hist;
    contSlices = cont;
    prefetchTable = nullptr;
    ttMove = tt;
    skipQuiets = false;

    BitBoard king = board->getBitboard(K + board->getSideToMove());
    assert(king != 0);  // king must exist
    kingSquare = Board::popLsb(king);
    assert(kingSquare < 64);

    checkMask = ~static_cast<BitBoard>(0);
    BitBoard checkers = board->getCheckers();
    if (checkers) {
        BitBoard inBetween = 0;
        BitBoard checks = checkers;
        while (checks) {
            inBetween |= board->sqBetween[kingSquare][Board::popLsb(checks)];
        }
        checkMask = inBetween | checkers;
    }

    // Worked out when king moves are first generated, see kingDanger().
    kingDangerValid = false;
}

bool MoveGenerator::isMoveLegal(Move move) {
    BitBoardEnum piece = board->getPieceOnSquare(move.from());
    BitBoard pieceBoard = board->getBitboard(piece);
    BitBoard fromBB = board->sqBB[move.from()];
    BitBoard toBB = board->sqBB[move.to()];
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoard ownBoard = board->getBitboard(board->getSideToMove());
    BitBoard enemyBoard = board->getBitboard(board->getOtherSide());
    bool isCapture = (enemyBoard & toBB) > 0;

    //There is no piece to move
    if (piece == All) return false;

    // Cannot capture the king (guards against TT hash collisions producing king-capture moves)
    if (toBB & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))) return false;

    // We cannot move enemy piece
    if (fromBB & enemyBoard) return false;

    // If we are not castling we cannot capture own piece
    if (move.getMoveType() != CASTLING && ownBoard & toBB) return false;

    // A CASTLING move must originate from the side's king. Without this check a TT castle move
    // retrieved via hash collision passes isMoveLegalSliders (which ignores move type) when a
    // rook happens to occupy the king's former square and can slide to the castle destination.
    if (move.getMoveType() == CASTLING &&
        piece != static_cast<BitBoardEnum>(K + board->getSideToMove())) return false;

    // A PROMOTION or EN_PASSANT move must originate from the side's pawn. Without this check a
    // TT move of either type retrieved via hash collision passes isMoveLegalSliders when a
    // slider occupies the pawn's former square. A promotion collision corrupts the board by
    // turning the slider into a phantom pawn (revert always restores P, not the original piece).
    // An EP collision removes the wrong captured pawn and misplaces the piece on the board.
    BitBoardEnum ownPawn = static_cast<BitBoardEnum>(P + board->getSideToMove());
    if ((move.getMoveType() == PROMOTION || move.getMoveType() == EN_PASSANT) &&
        piece != ownPawn) return false;

    BitBoardEnum normPiece = static_cast<BitBoardEnum>(piece - board->getSideToMove());

    // In double check only king moves are legal — a non-king move can capture one checker
    // but the second checker still gives check, so it doesn't resolve the position
    if (board->countSetBits(board->getCheckers()) >= 2 && normPiece != K) return false;
    switch (normPiece) {
    case P: {
        MoveList list;
        generatePawnMoves(*board, list, kingSquare, board->getPins(), board->getSnipers());
        for (int i = 0; i < list.counter; i++) {
            if (list.moves[i].value == move.value) return true;
        }
        break;
    }
    case N:{
        if (board->getPins() & fromBB) return false;
        BitBoard targets = board->getKnightMask(move.from()) & ~ownBoard & checkMask;
        if (targets & toBB) return true;
    }
        break;
    case B:      
        if (isMoveLegalSliders(move, isCapture, board->getBishopMagics(move.from()), pieceBoard, enemyBoard, emptySquares)) return true;
        break;
    case R:
        if (isMoveLegalSliders(move, isCapture, board->getRookMagics(move.from()), pieceBoard, enemyBoard, emptySquares)) return true;
        break;
    case Q:
        if (isMoveLegalSliders(move, isCapture, board->getBishopMagics(move.from()) | board->getRookMagics(move.from()), pieceBoard, enemyBoard, emptySquares)) return true;
        break;
    case K: {
        // Guard against TT-collision moves targeting a pawn-attacked square.
        // generateKingMoves filters via the pawn bitboard, but an inconsistent
        // board state can cause it to miss this check.  A direct bitboard query
        // here is always safe (pawns are not blocked by intervening pieces).
        BitBoard enemyPawnAtks = pawnAttacks(
            board->getBitboard(static_cast<BitBoardEnum>(P + board->getOtherSide())),
            board->getOtherSide());
        if (enemyPawnAtks & toBB) return false;
        MoveList list;
        generateKingMoves(*board, list, board->getCheckers(), kingSquare, board->getPins(), board->getSnipers());
        for (int i = 0; i < list.counter; i++) {
            if (list.moves[i].value == move.value) return true;
        }
        break;
    }
    default:
        return false;
    }
        
    return false;

}

bool MoveGenerator::isMoveLegalSliders(Move move, bool isCapture, BitBoard moves, BitBoard pieceBoard, BitBoard enemyBoard, BitBoard emptySquares) {
    int fromSq = 0;
    BitBoard toBB = board->sqBB[move.to()];    
    
    fromSq = move.from();
    moves = makeLegalMoves(*board, moves, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);
    int toSq = 0;

    if (isCapture) {
        BitBoard captures = moves & enemyBoard;                  
        if ((captures & toBB)> 0) return true;
    }
    else {
        BitBoard silentMoves = moves & emptySquares;
        while (silentMoves) {
            toSq = Board::popLsb(silentMoves);
            if (move.from() == fromSq && move.to() == toSq) return true;
        }
    }

    
    return false;
}

Move MoveGenerator::next() {
    lastHasSee = false;

  

    switch (currentStage) {

        case TT_MOVE:
            currentStage = GEN_NOISY;
            
            if (ttMove) {
                if (isMoveLegal(ttMove)) {
                    ttMoveFound = true;
                    bool isCapture = board->getPieceOnSquare(ttMove.to()) != All;
                    if (onlyNoisy && isCapture) {
                        return ttMove;
                    }
                    if (!onlyNoisy) {
                        return ttMove;
                    }
                }
            }
            
            [[fallthrough]];
        case GEN_NOISY:
            currentStage = GOOD_NOISY;
            if (board->countSetBits(board->getCheckers()) < 2) {
                generateKnightNoisy();
                generateBishopNoisy();
                generateRookNoisy();
                generateQueenNoisy();
                generatePawnNoisy();
            }
            generateKingNoisy();

            sortNoisyMoves();
            [[fallthrough]];
        case GOOD_NOISY:
            
            //Return good noisy
            if (noisyIdx < noisyCount) {
                pickBestNoisy();
                if (noisyMoves[noisyIdx].score() > 0) {
                    lastHasSee = noisyMoves[noisyIdx].hasSee;
                    lastSee = noisyMoves[noisyIdx].see;
                    return noisyMoves[noisyIdx++].move;
                }
            }

            // if no moves left, next stage
            currentStage = GEN_QUIET;
            [[fallthrough]];
        case GEN_QUIET:
            currentStage = QUIET;
            //Generate quite
            //Score
            if (!skipQuiets) {
                if (!onlyNoisy || board->getCheckers() != 0) {

                    if (board->countSetBits(board->getCheckers()) < 2) {
                        generateKnightQuiet();
                        generateBishopQuiet();
                        generateRookQuiet();
                        generateQueenQuiet();
                        generatePawnQuiet();
                    }

                    generateKingQuiet();
                    scoreQuietMoves();
                }
            }
            
            [[fallthrough]];
        case QUIET:
            //Return quiet
            // if no more moves left, next stage
            if (!skipQuiets) {
                if (quietIdx < quietCount) {
                    pickBest(quietMoves, quietIdx, quietCount);
                    return quietMoves[quietIdx++].move;
                }
            }

            currentStage = BAD_NOISY;
            [[fallthrough]];

        case BAD_NOISY:
            //Return bad noisy
            // if no more moves left, next stage
            if (noisyIdx < noisyCount) {
                pickBestNoisy();
                lastHasSee = noisyMoves[noisyIdx].hasSee;
                lastSee = noisyMoves[noisyIdx].see;
                return noisyMoves[noisyIdx++].move;
            }
            currentStage = END;
            [[fallthrough]];
        default:
            return Move();

    };

}

// Moves noisyMoves[noisyIdx] to the best remaining noisy move. Scores of
// captures start out as an upper bound (see sortNoisyMoves()); the SEE is
// only worked out for a move that would otherwise be picked. Once the best
// key belongs to an exact score, no other move can beat it, so the pick is
// the same as with every score exact.
void MoveGenerator::pickBestNoisy() {
    for (;;) {
        pickBest(noisyMoves, noisyIdx, noisyCount);
        ScoredMove& best = noisyMoves[noisyIdx];
        if (best.exact) {
            return;
        }
        const Move move = best.move;
        const int seeValue = See::see(*board, move.from(), move.to(), board->getSideToMove());
        const int score = best.score() + seeValue - See::pieceMaterialScoreArray[board->getPieceOnSquare(move.to())];
        best.see = static_cast<int16_t>(seeValue);
        best.hasSee = true;
        best.exact = true;
        best.key = makeKey(score, move);
    }
}

void MoveGenerator::sortNoisyMoves() {
    int side = 0;
    if (board->getSideToMove() == Black) {
        side = 1;
    }

    for (int i = 0; i < noisyCount; i++) {
        if (noisyMoves[i].move.value == ttMove.value) {
	        noisyMoves[i] = noisyMoves[--noisyCount];
            i--;
            continue;
        }

        const Move move = noisyMoves[i].move;
        int score = noisyMoves[i].score();
        using namespace See;
        //TODO - This does not handle En passant properly. En passant get 0 score
        if (board->getPieceOnSquare(move.to()) != All) {
            score = history->capturedPieceScore(board->getPieceOnSquare(move.from()), move.to(), board->getPieceOnSquare(move.to()))/16;
            // The SEE is added when the move is a candidate for being picked.
            // It is never more than the value of the captured piece, which
            // makes this an upper bound until then.
            score += pieceMaterialScoreArray[board->getPieceOnSquare(move.to())];
            noisyMoves[i].exact = false;
        }

        if (move.getMoveType() == PROMOTION && move.getPromotionType(White) == Q) {
            score += pieceMaterialScoreArray[Q] - pieceMaterialScoreArray[P];
        }

        if (prefetchTable) {
            prefetchTable->prefetch(board->estimateKeyAfter(move));
        }
        noisyMoves[i].key = makeKey(score, move);
    }

    // Ordered lazily by next(), see pickBest().
}

void MoveGenerator::scoreQuietMoves() {
    const int side = (board->getSideToMove() == Black);
    const BitBoard threats = board->getThreats();
    const History::ButterflySide& butterfly = history->butterflyTable(side);
    const History::PieceToTable& pieceTo = history->pieceToTable();

    // A missing slice adds 0 * weight / 100 = 0, the same as skipping it.
    const History::ContSlice* cont[History::CONT_PLIES];
    for (int k = 0; k < History::CONT_PLIES; k++) {
        cont[k] = (contSlices && contSlices[k]) ? contSlices[k] : &History::zeroSlice;
    }
    const int w0 = movegenContWeight1Ply();
    const int w1 = movegenContWeight2Ply();
    const int w2 = movegenContWeight4Ply();
    const int w3 = movegenContWeight6Ply();

    for (int i = 0; i < quietCount; i++) {
        
        if (quietMoves[i].move.value == ttMove.value){
            quietMoves[i] = quietMoves[--quietCount]; 
            i--;
            continue;
        }
        const Move move = quietMoves[i].move;
        const int from = move.from();
        const int to = move.to();
        const BitBoardEnum piece = board->getPieceOnSquare(from);
        const int fromAttacked = (threats >> from) & 1;
        const int toAttacked = (threats >> to) & 1;

        int score = quietMoves[i].score();
        score += butterfly[from][to][fromAttacked][toAttacked];
        score += pieceTo[piece][to][fromAttacked][toAttacked];
        score += (*cont[0])[piece][to] * w0 / 100;
        score += (*cont[1])[piece][to] * w1 / 100;
        score += (*cont[2])[piece][to] * w2 / 100;
        score += (*cont[3])[piece][to] * w3 / 100;
        quietMoves[i].key = makeKey(score, move);
    }

    // Ordered lazily by next(), see pickBest().

}

void MoveGenerator::generatePawnNoisy() {
    BitBoard allPieces = board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::P + board->getSideToMove());
    BitBoard pawns = board->getBitboard(movedPiece);
    BitBoardEnum sideToMove = board->getSideToMove();
    BitBoard enemyBoard = board->getEnemyBoard();

    // Without a capture, a promotion or en passant there is nothing to
    // generate, whatever the pins are: they only take moves away.
    if (board->getEnPassantSq() == Board::noSq) {
        BitBoard candidates = 0;
        if (sideToMove == White) {
            candidates = (((pawns & ~Board::FileHMask) << 7) | ((pawns & ~Board::FileAMask) << 9)) & enemyBoard;
            candidates |= (pawns << 8) & ~allPieces & Board::Rank8Mask;
        }
        else {
            candidates = (((pawns & ~Board::FileAMask) >> 7) | ((pawns & ~Board::FileHMask) >> 9)) & enemyBoard;
            candidates |= (pawns >> 8) & ~allPieces & Board::Rank1Mask;
        }
        if (!(candidates & checkMask)) {
            return;
        }
    }

    BitBoard pinnedPawns = pawns & board->getPins();
    pawns &= ~pinnedPawns;


    int pawnIncrement = 8;
    int pawnDoubleIncrement = 16;
    int pawnCaptureLeftIncrement = 7;
    int pawnCaptureRightIncrement = 9;
    int enPassantIncrement = -8;
    BitBoard doublePushRank = Board::Rank3Mask;
    BitBoard promotionRank = Board::Rank8Mask;

    if (sideToMove == BitBoardEnum::Black) {
        pawnDoubleIncrement = -16;
        pawnIncrement = -8;
        pawnCaptureLeftIncrement = -7;
        pawnCaptureRightIncrement = -9;
        doublePushRank = Board::Rank6Mask;
        promotionRank = Board::Rank1Mask;
    }

    BitBoardEnum queenPromo = static_cast<BitBoardEnum>(BitBoardEnum::Q + sideToMove);
    BitBoardEnum bishopPromo = static_cast<BitBoardEnum>(BitBoardEnum::B + sideToMove);
    BitBoardEnum knightPromo = static_cast<BitBoardEnum>(BitBoardEnum::N + sideToMove);
    BitBoardEnum rookPromo = static_cast<BitBoardEnum>(BitBoardEnum::R + sideToMove);

    BitBoard singlePush = 0;
    BitBoard promotions = 0;
    BitBoard nwAttacks = 0;
    BitBoard neAttacks = 0;
    BitBoard promoNWAttacks = 0;
    BitBoard promoNEAttacks = 0;



    if (sideToMove == White) {
        singlePush = (pawns << 8) & ~allPieces;
        neAttacks = ((pawns & ~Board::FileHMask) << 7) & enemyBoard;
        nwAttacks = ((pawns & ~Board::FileAMask) << 9) & enemyBoard;
    }
    else {
        singlePush = (pawns >> 8) & ~allPieces;
        neAttacks = ((pawns & ~Board::FileAMask) >> 7) & enemyBoard;
        nwAttacks = ((pawns & ~Board::FileHMask) >> 9) & enemyBoard;
    }


    //Checking pinned pieces individually
    BitBoard pinnedPawnSinglePush = 0;
    BitBoard pinnedNEAttack = 0;
    BitBoard pinnedNWAttack = 0;
    int pinnedSquare = 0;

    while (pinnedPawns) {
        pinnedSquare = Board::popLsb(pinnedPawns);
        BitBoard pinnedPawnBB = Board::sqBB[pinnedSquare];

        if (sideToMove == White) {
            pinnedPawnSinglePush = (pinnedPawnBB << 8) & ~allPieces;            
            pinnedNEAttack = ((pinnedPawnBB & ~Board::FileHMask) << 7) & enemyBoard;
            pinnedNWAttack = ((pinnedPawnBB & ~Board::FileAMask) << 9) & enemyBoard;
        }
        else {
            pinnedPawnSinglePush = (pinnedPawnBB >> 8) & ~allPieces;
            pinnedNEAttack = ((pinnedPawnBB & ~Board::FileAMask) >> 7) & enemyBoard;
            pinnedNWAttack = ((pinnedPawnBB & ~Board::FileHMask) >> 9) & enemyBoard;
        }
        singlePush |= makeLegalMoves(*board, pinnedPawnSinglePush, board->getPins(), checkMask, board->getSnipers(), pinnedSquare, kingSquare);
        neAttacks |= makeLegalMoves(*board, pinnedNEAttack, board->getPins(), checkMask, board->getSnipers(), pinnedSquare, kingSquare);
        nwAttacks |= makeLegalMoves(*board, pinnedNWAttack, board->getPins(), checkMask, board->getSnipers(), pinnedSquare, kingSquare);
    }


    
    singlePush &= checkMask;
    neAttacks &= checkMask;
    nwAttacks &= checkMask;
    


    promotions = (singlePush & promotionRank);
    singlePush &= ~promotionRank;
    promoNEAttacks = (neAttacks & promotionRank);
    promoNWAttacks = (nwAttacks & promotionRank);
    neAttacks &= ~promotionRank;
    nwAttacks &= ~promotionRank;

    int square = 0;

    while (promotions) {
        square = Board::popLsb(promotions);
        addNoisy(Move::make<PROMOTION>(square - pawnIncrement, square, Q));
        addNoisy(Move::make<PROMOTION>(square - pawnIncrement, square, B));
        addNoisy(Move::make<PROMOTION>(square - pawnIncrement, square, R));
        addNoisy(Move::make<PROMOTION>(square - pawnIncrement, square, N));
    }

    while (nwAttacks) {
        square = Board::popLsb(nwAttacks);
        assert(!(board->sqBB[square] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
        addNoisy(Move::make<NORMAL>(square - pawnCaptureRightIncrement, square));
    };

    while (neAttacks) {
        square = Board::popLsb(neAttacks);
        assert(!(board->sqBB[square] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
        addNoisy(Move::make<NORMAL>(square - pawnCaptureLeftIncrement, square));
    }

    while (promoNEAttacks) {
        square = Board::popLsb(promoNEAttacks);
        assert(!(board->sqBB[square] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, Q));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, B));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, R));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, N));
    }

    while (promoNWAttacks) {
        square = Board::popLsb(promoNWAttacks);
        assert(!(board->sqBB[square] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, Q));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, B));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, R));
        addNoisy(Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, N));
    }

    if (board->getEnPassantSq() != Board::noSq) {

        while (pawns)
        {
            int fromSq = Board::popLsb(pawns);
            int toSq = fromSq + pawnIncrement;
            BitBoard fromSqBoard = Board::sqBB[fromSq];
            BitBoard attack = 0;

            if (sideToMove == BitBoardEnum::White) {
                attack = Board::sqBB[board->getEnPassantSq()] & (board->southEastOne(fromSqBoard) | board->southWestOne(fromSqBoard));
            }
            else {
                attack = Board::sqBB[board->getEnPassantSq()] & (board->northEastOne(fromSqBoard) | board->northWestOne(fromSqBoard));
            }

            while (attack != 0) {

                toSq = Board::popLsb(attack);
                int capturedPawnSq = board->getEnPassantSq() - pawnIncrement;
                assert(capturedPawnSq >= 0 && capturedPawnSq < 64);
                assert(board->sqBB[capturedPawnSq] & board->getBitboard(static_cast<BitBoardEnum>(P + board->getOtherSide())));
                BitBoard checkers = 0;
                BitBoard all = board->getBitboard(All);
                //Removing current attacking pawn and enpassant pawn from board to perform check check
                BitBoard toBeRemoved = (Board::sqBB[fromSq] | Board::sqBB[capturedPawnSq]);

                //Remove both pawns from old pos, then add in new pos
                all &= ~toBeRemoved;
                all |= Board::sqBB[toSq];


                checkers |= Board::rookAttacks(kingSquare, all) & (board->getBitboard(Q + board->getOtherSide()) | board->getBitboard(R + board->getOtherSide()));
                checkers |= Board::bishopAttacks(kingSquare, all) & (board->getBitboard(Q + board->getOtherSide()) | board->getBitboard(B + board->getOtherSide()));

                if (checkers == 0) {
                    addNoisy(Move::make<MoveType::EN_PASSANT>(fromSq, toSq));
                }
            }

        }
    }
}

void MoveGenerator::generatePawnQuiet() {
    BitBoard allPieces = board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::P + board->getSideToMove());
    BitBoard pawns = board->getBitboard(movedPiece);
    BitBoardEnum sideToMove = board->getSideToMove();
    BitBoard enemyBoard = board->getEnemyBoard();

    BitBoard pinnedPawns = pawns & board->getPins();
    pawns &= ~pinnedPawns;


    int pawnIncrement = 8;
    int pawnDoubleIncrement = 16;
    BitBoard doublePushRank = Board::Rank3Mask;
    BitBoard promotionRank = Board::Rank8Mask;

    if (sideToMove == BitBoardEnum::Black) {
        pawnDoubleIncrement = -16;
        pawnIncrement = -8;
        doublePushRank = Board::Rank6Mask;
        promotionRank = Board::Rank1Mask;
    }

    BitBoard singlePush = 0;
    BitBoard doublePush = 0;
    BitBoard promotions = 0;




    if (sideToMove == White) {
        singlePush = (pawns << 8) & ~allPieces;
        doublePush = ((singlePush & doublePushRank) << 8) & ~allPieces;
    }
    else {
        singlePush = (pawns >> 8) & ~allPieces;
        doublePush = ((singlePush & doublePushRank) >> 8) & ~allPieces;
    }


    //Checking pinned pieces individually
    BitBoard pinnedPawnSinglePush = 0;
    BitBoard pinnedDoublePush = 0;
    int pinnedSquare = 0;

    while (pinnedPawns) {
        pinnedSquare = Board::popLsb(pinnedPawns);
        BitBoard pinnedPawnBB = Board::sqBB[pinnedSquare];

        if (board->getSideToMove() == White) {
            pinnedPawnSinglePush = (pinnedPawnBB << 8) & ~allPieces;
            pinnedDoublePush = ((pinnedPawnSinglePush & doublePushRank) << 8) & ~allPieces;
        }
        else {
            pinnedPawnSinglePush = (pinnedPawnBB >> 8) & ~allPieces;
            pinnedDoublePush = ((pinnedPawnSinglePush & doublePushRank) >> 8) & ~allPieces;
            
        }
        singlePush |= makeLegalMoves(*board, pinnedPawnSinglePush, board->getPins(), checkMask, board->getSnipers(), pinnedSquare, kingSquare);
        doublePush |= makeLegalMoves(*board, pinnedDoublePush, board->getPins(), checkMask, board->getSnipers(), pinnedSquare, kingSquare);
        
    }

    
    singlePush &= checkMask;
    doublePush &= checkMask;


    promotions = (singlePush & promotionRank);
    singlePush &= ~promotionRank;

    //Single push
    int square = 0;
    while (singlePush) {
        square = board->popLsb(singlePush);
        addQuiet(Move::make<NORMAL>(square - pawnIncrement, square));
    }

    while (doublePush) {
        square = board->popLsb(doublePush);
        addQuiet(Move::make<NORMAL>(square - pawnDoubleIncrement, square));
    }

    
}

void MoveGenerator::generatePawnMoves(Board& board, MoveList& moveList, int kingSquare, BitBoard pinned, BitBoard snipers)
{
    BitBoard allPieces = board.getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::P + board.getSideToMove());
    BitBoard pawns = board.getBitboard(movedPiece);
    BitBoardEnum sideToMove = board.getSideToMove();
    BitBoard enemyBoard = board.getEnemyBoard();

    BitBoard pinnedPawns = pawns & pinned;
    pawns &= ~pinnedPawns;


    int pawnIncrement = 8;
    int pawnDoubleIncrement = 16;
    int pawnCaptureLeftIncrement = 7;
    int pawnCaptureRightIncrement = 9;
    int enPassantIncrement = -8;
    BitBoard doublePushRank = board.Rank3Mask;
    BitBoard promotionRank = board.Rank8Mask;

    if (sideToMove == BitBoardEnum::Black) {
        pawnDoubleIncrement = -16;
        pawnIncrement = -8;
        pawnCaptureLeftIncrement = -7;
        pawnCaptureRightIncrement = -9;
        doublePushRank = board.Rank6Mask;
        promotionRank = board.Rank1Mask;
    }

    BitBoardEnum queenPromo = static_cast<BitBoardEnum>(BitBoardEnum::Q + board.getSideToMove());
    BitBoardEnum bishopPromo = static_cast<BitBoardEnum>(BitBoardEnum::B + board.getSideToMove());
    BitBoardEnum knightPromo = static_cast<BitBoardEnum>(BitBoardEnum::N + board.getSideToMove());
    BitBoardEnum rookPromo = static_cast<BitBoardEnum>(BitBoardEnum::R + board.getSideToMove());

    BitBoard singlePush = 0;
    BitBoard doublePush = 0;
    BitBoard promotions = 0;
    BitBoard nwAttacks = 0;
    BitBoard neAttacks = 0;
    BitBoard promoNWAttacks = 0;
    BitBoard promoNEAttacks = 0;

    

    if (board.getSideToMove() == White) {
        singlePush = (pawns << 8) & ~allPieces;        
        doublePush = ((singlePush & doublePushRank) << 8) & ~allPieces;
        neAttacks = ((pawns & ~board.FileHMask) << 7) & enemyBoard;
        nwAttacks = ((pawns & ~board.FileAMask) << 9) & enemyBoard;
    }
    else {
        singlePush = (pawns >> 8) & ~allPieces;
        doublePush = ((singlePush & doublePushRank) >> 8) & ~allPieces;
        neAttacks = ((pawns & ~board.FileAMask) >> 7) & enemyBoard;
        nwAttacks = ((pawns & ~board.FileHMask) >> 9) & enemyBoard;
    }

     
    //Checking pinned pieces individually
    BitBoard pinnedPawnSinglePush = 0;
    BitBoard pinnedDoublePush = 0;
    BitBoard pinnedNEAttack = 0;
    BitBoard pinnedNWAttack = 0;
    int pinnedSquare = 0;

    while (pinnedPawns) {
        pinnedSquare = board.popLsb(pinnedPawns);
        BitBoard pinnedPawnBB = board.sqBB[pinnedSquare];

        if (board.getSideToMove() == White) {
            pinnedPawnSinglePush = (pinnedPawnBB << 8) & ~allPieces;
            pinnedDoublePush = ((pinnedPawnSinglePush & doublePushRank) << 8) & ~allPieces;
            pinnedNEAttack = ((pinnedPawnBB & ~board.FileHMask) << 7) & enemyBoard;
            pinnedNWAttack = ((pinnedPawnBB & ~board.FileAMask) << 9) & enemyBoard;
        }
        else {
            pinnedPawnSinglePush = (pinnedPawnBB >> 8) & ~allPieces;
            pinnedDoublePush = ((pinnedPawnSinglePush & doublePushRank) >> 8) & ~allPieces;
            pinnedNEAttack = ((pinnedPawnBB & ~board.FileAMask) >> 7) & enemyBoard;
            pinnedNWAttack = ((pinnedPawnBB & ~board.FileHMask) >> 9) & enemyBoard;
        }
        singlePush |= makeLegalMoves(board, pinnedPawnSinglePush, pinned, checkMask, snipers, pinnedSquare, kingSquare);
        doublePush |= makeLegalMoves(board, pinnedDoublePush, pinned, checkMask, snipers, pinnedSquare, kingSquare);
        neAttacks |= makeLegalMoves(board, pinnedNEAttack, pinned, checkMask, snipers, pinnedSquare, kingSquare);
        nwAttacks |= makeLegalMoves(board, pinnedNWAttack, pinned, checkMask, snipers, pinnedSquare, kingSquare);
    }

    
    singlePush &= checkMask;
    doublePush &= checkMask;
    neAttacks &= checkMask;
    nwAttacks &= checkMask;
    


    promotions = (singlePush & promotionRank);
    singlePush &= ~promotionRank;
    promoNEAttacks = (neAttacks & promotionRank);
    promoNWAttacks = (nwAttacks & promotionRank);
    neAttacks &= ~promotionRank;
    nwAttacks &= ~promotionRank;

    //Single push
    int square = 0;
    while (singlePush) {
        square = board.popLsb(singlePush);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(square - pawnIncrement,square);
    }

    while (doublePush) {
        square = board.popLsb(doublePush);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(square - pawnDoubleIncrement, square);
    }

    while (promotions) {
        square = board.popLsb(promotions);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnIncrement, square, Q);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnIncrement, square, B);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnIncrement, square, R);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnIncrement, square, N);
    }

    while (nwAttacks) {
        square = board.popLsb(nwAttacks);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(square - pawnCaptureRightIncrement, square);
    };

    while (neAttacks) {
        square = board.popLsb(neAttacks);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(square - pawnCaptureLeftIncrement, square);
    }

    while (promoNEAttacks) {
        square = board.popLsb(promoNEAttacks);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, Q);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, B);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, R);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureLeftIncrement, square, N);
    }

    while (promoNWAttacks) {
        square = board.popLsb(promoNWAttacks);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, Q);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, B);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, R);
        moveList.moves[moveList.counter++] = Move::make<PROMOTION>(square - pawnCaptureRightIncrement, square, N);
    }

    if (board.getEnPassantSq() != Board::noSq) {
        
        while (pawns)
        {
            int fromSq = board.popLsb(pawns);
            int toSq = fromSq + pawnIncrement;
            BitBoard fromSqBoard = board.sqBB[fromSq];
            BitBoard attack = 0;

            if (sideToMove == BitBoardEnum::White) {
                attack = board.sqBB[board.getEnPassantSq()] & (board.southEastOne(fromSqBoard) | board.southWestOne(fromSqBoard));
            }
            else {
                attack = board.sqBB[board.getEnPassantSq()] & (board.northEastOne(fromSqBoard) | board.northWestOne(fromSqBoard));
            }

            while (attack != 0) {

                toSq = board.popLsb(attack);
                int capturedPawnSq = board.getEnPassantSq() - pawnIncrement;
                assert(capturedPawnSq >= 0 && capturedPawnSq < 64);
                assert(board.sqBB[capturedPawnSq] & board.getBitboard(static_cast<BitBoardEnum>(P + board.getOtherSide())));
                BitBoard checkers = 0;
                BitBoard all = board.getBitboard(All);
                //Removing current attacking pawn and enpassant pawn from board to perform check check
                BitBoard toBeRemoved = (board.sqBB[fromSq] | board.sqBB[capturedPawnSq]);

                //Remove both pawns from old pos, then add in new pos
                all &= ~toBeRemoved;
                all |= board.sqBB[toSq];
                
                
                checkers |= Board::rookAttacks(kingSquare, all) & (board.getBitboard(Q + board.getOtherSide()) | board.getBitboard(R + board.getOtherSide()));
                checkers |= Board::bishopAttacks(kingSquare, all) & (board.getBitboard(Q + board.getOtherSide()) | board.getBitboard(B + board.getOtherSide()));

                if(checkers == 0){
                    moveList.moves[moveList.counter++] = Move::make<MoveType::EN_PASSANT>(fromSq, toSq);
                }
            }

        }
    }
}

void MoveGenerator::generateKnightNoisy() {
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::N + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard knights = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (knights)
    {
        fromSq = Board::popLsb(knights);
        BitBoard moves = board->getKnightMask(fromSq);

        moves &= checkMask;

        BitBoard captures = moves & enemyBoard;
        // A pinned knight cannot move. Pins are only worked out when needed.
        if (!captures || (board->getPins() & Board::sqBB[fromSq])) {
            continue;
        }

        int toSq = 0;

        while (captures != 0) {
            toSq = Board::popLsb(captures);
            assert(!(board->sqBB[toSq] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
            addNoisy(Move::make<NORMAL>(fromSq, toSq));
        }
    }
}

void MoveGenerator::generateKnightQuiet() {
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoard allPieces = board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::N + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard knights = board->getBitboard(movedPiece) & ~board->getPins();

    int fromSq = 0;
    while (knights)
    {
        fromSq = Board::popLsb(knights);
        BitBoard moves = board->getKnightMask(fromSq);

        moves &= checkMask;

        BitBoard captures = moves & enemyBoard;
        BitBoard silentMoves = moves & emptySquares;

        int toSq = 0;
        while (silentMoves) {
            toSq = Board::popLsb(silentMoves);
            addQuiet(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateBishopNoisy() {
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::B + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard bishops = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (bishops) {
        fromSq = Board::popLsb(bishops);
        // Pins only take moves away: look at them when there is a capture.
        BitBoard captures = board->getBishopMagics(fromSq) & enemyBoard & checkMask;
        if (!captures) {
            continue;
        }
        captures = makeLegalMoves(*board, captures, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);

        int toSq = 0;

        while (captures != 0) {
            toSq = Board::popLsb(captures);
            assert(!(board->sqBB[toSq] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
            addNoisy(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateBishopQuiet() {
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::B + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard bishops = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (bishops) {
        fromSq = Board::popLsb(bishops);
        BitBoard moves = board->getBishopMagics(fromSq);

        moves = makeLegalMoves(*board, moves, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);

        BitBoard silentMoves = moves & emptySquares;
        int toSq = 0;

        while (silentMoves) {
            toSq = Board::popLsb(silentMoves);
            addQuiet(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateRookNoisy() {
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::R + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard rooks = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (rooks) {
        fromSq = Board::popLsb(rooks);
        // Pins only take moves away: look at them when there is a capture.
        BitBoard captures = board->getRookMagics(fromSq) & enemyBoard & checkMask;
        if (!captures) {
            continue;
        }
        captures = makeLegalMoves(*board, captures, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);

        int toSq = 0;
        while (captures != 0) {
            toSq = Board::popLsb(captures);
            assert(!(board->sqBB[toSq] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
            addNoisy(Move::make<NORMAL>(fromSq, toSq));
        }
    }
}

void MoveGenerator::generateRookQuiet() {
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::R + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard rooks = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (rooks) {
        fromSq = Board::popLsb(rooks);
        BitBoard moves = board->getRookMagics(fromSq);
        moves = makeLegalMoves(*board, moves, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);
        BitBoard silentMoves = moves & emptySquares;

        int toSq = 0;
        while (silentMoves) {
            toSq = Board::popLsb(silentMoves);
            addQuiet(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateQueenNoisy() {
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::Q + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard queens = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (queens) {
        fromSq = Board::popLsb(queens);
        // Pins only take moves away: look at them when there is a capture.
        BitBoard captures = (board->getBishopMagics(fromSq) | board->getRookMagics(fromSq)) & enemyBoard & checkMask;
        if (!captures) {
            continue;
        }
        captures = makeLegalMoves(*board, captures, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);
        

        int toSq = 0;
        while (captures) {
            toSq = Board::popLsb(captures);
            assert(!(board->sqBB[toSq] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
            addNoisy(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateQueenQuiet() {
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoardEnum movedPiece = static_cast<BitBoardEnum>(BitBoardEnum::Q + board->getSideToMove());
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard queens = board->getBitboard(movedPiece);

    int fromSq = 0;
    while (queens) {
        fromSq = Board::popLsb(queens);
        BitBoard moves = (board->getBishopMagics(fromSq) | board->getRookMagics(fromSq));
        moves = makeLegalMoves(*board, moves, board->getPins(), checkMask, board->getSnipers(), fromSq, kingSquare);
        BitBoard silentMoves = moves & emptySquares;

        int toSq = 0;
        while (silentMoves) {
            toSq = Board::popLsb(silentMoves);
            addQuiet(Move::make<NORMAL>(fromSq, toSq));
        }

    }
}

void MoveGenerator::generateKingNoisy() {
    BitBoard king = board->getBitboard(static_cast<BitBoardEnum>(K + board->getSideToMove()));
    int fromSq = board->popLsb(king);
    BitBoard captures = board->getKingMask(fromSq) & board->getEnemyBoard();
    if (captures) {
        captures &= ~kingDanger();
    }

    int toSq = 0;
    while (captures != 0) {
        toSq = board->popLsb(captures);
        assert(!(board->sqBB[toSq] & board->getBitboard(static_cast<BitBoardEnum>(K + board->getOtherSide()))));
        addNoisy(Move::make<NORMAL>(fromSq, toSq));
    }
}

void MoveGenerator::generateKingQuiet() {
    BitBoard emptySquares = ~board->getBitboard(BitBoardEnum::All);
    BitBoard allPieces = board->getBitboard(All);
    BitBoardEnum sideToMove = board->getSideToMove();
    BitBoard king = board->getBitboard(static_cast<BitBoardEnum>(K + board->getSideToMove()));


    int fromSq = board->popLsb(king);
    BitBoard silentMoves = board->getKingMask(fromSq) & emptySquares;
    if (silentMoves) {
        silentMoves &= ~kingDanger();
    }

    int toSq = 0;
    while (silentMoves) {
        toSq = board->popLsb(silentMoves);
        addQuiet(Move::make<NORMAL>(fromSq, toSq));
    }

    Move castles[2];
    int nCastles = generateCastlingMoves(fromSq, castles);
    for (int i = 0; i < nCastles; i++) addQuiet(castles[i]);
}

BitBoard MoveGenerator::pawnAttacks(BitBoard pawns,BitBoardEnum color) {
    BitBoard attacks = 0;
    if (color == White) {
        attacks |= ((pawns & ~Board::FileHMask) << 7);
        attacks |= ((pawns & ~Board::FileAMask) << 9);
    }
    else {
        attacks |= ((pawns & ~Board::FileAMask) >> 7);
        attacks |= ((pawns & ~Board::FileHMask) >> 9);
    }
    return attacks;
}

BitBoard MoveGenerator::pawnAttacks(Board &board, BitBoardEnum color) {
    
    BitBoard pawns = board.getBitboard(P + color);
    return pawnAttacks(pawns, color);

    
}

BitBoard MoveGenerator::makeLegalMoves(Board &board, BitBoard moves, BitBoard pinned, BitBoard checkMask, BitBoard snipers, int fromSq, int kingSquare) {
    
    moves &= checkMask;

    // We are pinned
    if ((pinned & board.sqBB[fromSq]) > 0) {
        BitBoard sniperCopy = snipers;
        while (sniperCopy) {
            int sniperSquare = board.popLsb(sniperCopy);
            BitBoard inBetween = board.sqBetween[kingSquare][sniperSquare] & board.sqBB[fromSq];
            if (inBetween > 0) {
                inBetween = board.sqBetween[kingSquare][sniperSquare] | board.sqBB[sniperSquare];
                moves &= inBetween;
            }
        }
    }
    return moves;
}

void MoveGenerator::computeKingDanger() {
    BitBoard danger = 0;

    // Enemy knights
    BitBoard enemyKnights = board->getBitboard(static_cast<BitBoardEnum>(N + board->getOtherSide()));
    while (enemyKnights) {
        danger |= board->getKnightMask(board->popLsb(enemyKnights));
    }

    // Enemy king
    BitBoard otherKing = board->getBitboard(K + board->getOtherSide());
    danger |= board->getKingMask(board->popLsb(otherKing));

    // Enemy sliders. Our own king is removed from the occupancy so a checking
    // slider also marks the square *behind* the king as unsafe (king can't retreat along the ray).
    BitBoard all = board->getBitboard(All) & ~board->getBitboard(K + board->getSideToMove());
    BitBoard enemyRooks = board->getBitboard(Q + board->getOtherSide()) | board->getBitboard(R + board->getOtherSide());
    BitBoard enemyBishops = board->getBitboard(Q + board->getOtherSide()) | board->getBitboard(B + board->getOtherSide());

    while (enemyRooks) {
        int sq = board->popLsb(enemyRooks);
        danger |= Board::rookAttacks(sq, all);
    }
    while (enemyBishops) {
        int sq = board->popLsb(enemyBishops);
        danger |= Board::bishopAttacks(sq, all);
    }

    // Enemy pawns
    danger |= pawnAttacks(*board, board->getOtherSide());
    kingDangerMask = danger;
}

struct CastleSpec {
    BitBoard emptySquares;
    BitBoard safeSquares;
    int kingOffset;
};

constexpr BitBoard bit(int sq) { return BitBoard(1) << sq; }

constexpr CastleSpec CASTLES[4] = {
    {bit(5) | bit(6), bit(5) | bit(6), 2 },
    {bit(1) | bit(2) | bit(3), bit(2) | bit(3), -2},
    {bit(61) | bit(62), bit(61) | bit(62), 2},
    {bit(57) | bit(58) | bit(59), bit(58) | bit(59), -2}
};

int MoveGenerator::generateCastlingMoves(int kingSq, Move out[2]) {
    bool right[4] = { board->getCastleRightsWK(), board->getCastleRightsWQ(), board->getCastleRightsBK(), board->getCastleRightsBQ() };

    BitBoard allPieces = board->getBitboard(All);
    BitBoard enemyBoard = board->getEnemyBoard();
    BitBoard king = board->getBitboard(static_cast<BitBoardEnum>(K + board->getSideToMove()));

    //Check if it is black or white to select correct castle spec
    int firstIdx = (board->getSideToMove() == White) ? 0 : 2;

    int moveCount = 0;

    for (int i = firstIdx; i < firstIdx + 2; i++) {
        const CastleSpec& spec = CASTLES[i];
        if (!right[i]) continue;
        if (allPieces & spec.emptySquares) continue;
        if (board->getThreats() & (spec.safeSquares | king)) continue;
        out[moveCount++] = Move::make<CASTLING>(kingSq, kingSq + spec.kingOffset);
    }
    return moveCount;

}

void MoveGenerator::generateKingMoves(Board &board, MoveList &moveList, BitBoard checkers, int kingSquare, BitBoard pinned, BitBoard snipers)
{
    BitBoard emptySquares = ~board.getBitboard(BitBoardEnum::All);
    BitBoard allPieces = board.getBitboard(All);
    BitBoardEnum sideToMove = board.getSideToMove();
    BitBoard king = board.getBitboard(static_cast<BitBoardEnum>(K + board.getSideToMove()));
    

    int fromSq = board.popLsb(king);
    BitBoard moves = board.getKingMask(fromSq) & ~kingDanger();

    BitBoard captures = moves & board.getEnemyBoard();
    BitBoard silentMoves = moves & emptySquares;

    int toSq = 0;
    while (silentMoves) {
        toSq = board.popLsb(silentMoves);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(fromSq, toSq);
    }

    while (captures != 0) {
        toSq = board.popLsb(captures);
        moveList.moves[moveList.counter++] = Move::make<NORMAL>(fromSq, toSq);
    }

    Move castles[2];
    int nCastles = generateCastlingMoves(fromSq, castles);
    for (int i = 0; i < nCastles; i++) moveList.moves[moveList.counter++] = castles[i];
    
}

