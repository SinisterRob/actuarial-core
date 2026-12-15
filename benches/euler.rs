//! Run with cargo bench --bench euler. Fixture construction is outside timing.
use actuarial_core::capital_allocation::{
    euler_rvar_allocation, euler_sd_allocation, euler_tvar_allocation,
};
use std::{hint::black_box, time::Instant};

fn median_ns(mut run: impl FnMut(), repeats: u32) -> u128 {
    run();
    let mut times = [0; 11];
    for elapsed in &mut times {
        let start = Instant::now();
        for _ in 0..repeats {
            run();
        }
        *elapsed = start.elapsed().as_nanos() / u128::from(repeats);
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn main() {
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    println!("lines,scenarios,method,median_ns");
    for (d, n, repeats) in [(2, 1024, 64), (8, 4096, 8), (32, 16384, 1)] {
        let data: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                (0..n)
                    .map(|i| {
                        let shock = f64::from(i % 64);
                        let shift = f64::from(i / 64 % 8);
                        match j {
                            0 => 128.0 + shock + shift,
                            1 => -shift - shock / 2.0,
                            _ => 10.0 + f64::from(j + 1) * shock,
                        }
                    })
                    .collect()
            })
            .collect();
        let lines = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        for method in ["tvar", "rvar", "sd"] {
            let ns = median_ns(
                || {
                    let input = black_box(&lines);
                    let result = match method {
                        "tvar" => euler_tvar_allocation(input, 0.99),
                        "rvar" => euler_rvar_allocation(input, 0.9, 0.975),
                        _ => euler_sd_allocation(input, 2.0),
                    };
                    black_box(result.unwrap());
                },
                repeats,
            );
            println!("{d},{n},{method},{ns}");
        }
    }
}
