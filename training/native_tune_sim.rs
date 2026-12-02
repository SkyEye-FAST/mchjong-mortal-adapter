//! Batched, seeded single-hand simulation for lightweight policy training.

use std::collections::HashMap;
use std::env;
use std::io::{self, BufReader, BufWriter, Read, Write};

use native_bot::action_codec::{action_space, legal_mask, pick_by_logits};
use native_bot::adapt::{obs_and_legal_3p, obs_and_legal_4p};
use riichienv_core::action::{Action, Phase};
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state_3p::GameState3P;

enum Game {
    Three(Box<GameState3P>),
    Four(Box<GameState>),
}

impl Game {
    fn new(players: u8, seed: u64) -> Self {
        let rule = GameRule::default_tenhou();
        let wind = (seed % 2) as u8;
        match players {
            3 => Self::Three(Box::new(GameState3P::new(3, true, Some(seed), wind, rule))),
            4 => Self::Four(Box::new(GameState::new(0, true, Some(seed), wind, rule))),
            _ => unreachable!("unsupported player count"),
        }
    }

    fn active(&self) -> Vec<u8> {
        let (done, advance, phase, turn, responders) = match self {
            Self::Three(s) => (
                s.is_done,
                s.needs_initialize_next_round,
                s.phase,
                s.current_player,
                &s.active_players,
            ),
            Self::Four(s) => (
                s.is_done,
                s.needs_initialize_next_round,
                s.phase,
                s.current_player,
                &s.active_players,
            ),
        };
        if done || advance {
            Vec::new()
        } else if phase == Phase::WaitAct {
            vec![turn]
        } else {
            responders.clone()
        }
    }

    fn observe(&mut self, seat: u8) -> (Vec<f32>, Vec<Action>) {
        match self {
            Self::Three(s) => obs_and_legal_3p(s, seat),
            Self::Four(s) => obs_and_legal_4p(s, seat),
        }
    }

    fn step(&mut self, actions: &HashMap<u8, Action>) {
        let error = match self {
            Self::Three(s) => {
                s.step(actions);
                &s.last_error
            }
            Self::Four(s) => {
                s.step(actions);
                &s.last_error
            }
        };
        assert!(error.is_none(), "simulation rejected a legal action: {error:?}");
    }

    fn done(&self) -> bool {
        match self {
            Self::Three(s) => s.is_done,
            Self::Four(s) => s.is_done,
        }
    }

    fn score(&self, seat: usize) -> i32 {
        match self {
            Self::Three(s) => s.players[seat].score - 35_000,
            Self::Four(s) => s.players[seat].score - 25_000,
        }
    }
}

struct Decision {
    game: usize,
    seat: u8,
    legal: Vec<Action>,
    mask: Vec<u8>,
    obs: Vec<f32>,
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    let players: u8 = args[1].parse().expect("player count");
    let first_seed: u64 = args[2].parse().expect("first seed");
    let deals: u64 = args[3].parse().expect("deal count");
    let mut games: Vec<_> = (first_seed..first_seed + deals)
        .flat_map(|seed| (0..players).map(move |_| Game::new(players, seed)))
        .collect();
    let forced_logits = vec![0.0; action_space(players)];
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = BufWriter::new(io::stdout().lock());

    for _ in 0..1000 {
        if games.iter().all(Game::done) {
            output.write_all(&u32::MAX.to_le_bytes())?;
            for (index, game) in games.iter().enumerate() {
                output.write_all(&game.score(index % usize::from(players)).to_le_bytes())?;
            }
            return output.flush();
        }

        let mut decisions = Vec::new();
        let mut moves = vec![HashMap::new(); games.len()];
        for (index, game) in games.iter_mut().enumerate() {
            for seat in game.active() {
                let (obs, legal) = game.observe(seat);
                if legal.is_empty() {
                    continue;
                }
                let mask = legal_mask(&legal, players);
                assert!(mask.contains(&1), "no encodable legal actions");
                if mask.iter().filter(|&&value| value == 1).count() == 1 {
                    let action = pick_by_logits(&legal, &forced_logits, players).unwrap();
                    moves[index].insert(seat, action);
                } else {
                    decisions.push(Decision {
                        game: index,
                        seat,
                        legal,
                        mask,
                        obs,
                    });
                }
            }
        }

        output.write_all(&(decisions.len() as u32).to_le_bytes())?;
        for decision in &decisions {
            output.write_all(&(decision.game as u32).to_le_bytes())?;
            output.write_all(&[decision.seat])?;
            output.write_all(&decision.mask)?;
            for value in &decision.obs {
                output.write_all(&value.to_le_bytes())?;
            }
        }
        output.flush()?;
        let mut selected = vec![0; decisions.len()];
        input.read_exact(&mut selected)?;
        for (decision, index) in decisions.into_iter().zip(selected) {
            assert_eq!(decision.mask[usize::from(index)], 1, "illegal policy action");
            let mut logits = vec![0.0; action_space(players)];
            logits[usize::from(index)] = 1.0;
            let action = pick_by_logits(&decision.legal, &logits, players).unwrap();
            moves[decision.game].insert(decision.seat, action);
        }
        for (game, actions) in games.iter_mut().zip(&moves) {
            game.step(actions);
        }
    }
    panic!("simulation exceeded the step limit");
}
