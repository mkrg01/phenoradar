//! Reproduce the seeded MT19937 permutation of legacy NumPy RandomState.
//! Use the same bounded generator for enrichment draws.
pub(crate) fn generator(seed: u32) -> impl FnMut(u32) -> usize {
    let mut state = [0_u32; 624];
    state[0] = seed;
    for i in 1..624 {
        let x = state[i - 1];
        state[i] = (x ^ (x >> 30))
            .wrapping_mul(1812433253)
            .wrapping_add(i as u32);
    }
    let mut pos = 624;
    let mut draw = move || {
        if pos == 624 {
            for j in 0..624 {
                let x = (state[j] & 0x80000000) | (state[(j + 1) % 624] & 0x7fffffff);
                state[j] = state[(j + 397) % 624] ^ (x >> 1) ^ ((x & 1) * 0x9908b0df);
            }
            pos = 0;
        }
        let mut x = state[pos];
        pos += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    };
    move |i| {
        if i == 0 {
            return 0;
        }
        let mask = u32::MAX >> i.leading_zeros();
        loop {
            let j = (draw() & mask) as usize;
            if j <= i as usize {
                return j;
            }
        }
    }
}

pub(super) fn shuffle<T>(items: &mut [T], seed: u32) {
    let mut draw = generator(seed);
    for i in (1..items.len()).rev() {
        items.swap(i, draw(i as u32));
    }
}

#[test]
fn legacy_permutation() {
    let mut a: Vec<_> = (0..20).collect();
    shuffle(&mut a, 42);
    assert_eq!(
        a,
        [
            0, 17, 15, 1, 8, 5, 11, 3, 18, 16, 13, 2, 9, 19, 4, 12, 7, 10, 14, 6
        ]
    );
}
