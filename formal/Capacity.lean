/-
In Mathlib v4.22.0 with Lean 4.22.0, run
  lake env lean -j2 -o Capacity.olean Capacity.lean

This synthetic game has four colours and two keys. Drawing twice without
replacement gives twelve ordered pairs. The raw score sums correct answers
over all 24 pair-key combinations. The deterministic encoder sees the pair
but never the queried key. Each decoded pair gives one answer per key.

The bounds concern message alphabet size, never mutual information.
They do not bound the six-colour empirical Model-stitch pilot.
-/
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace StitchCapacity

open Finset
open scoped BigOperators

abbrev Colour := Fin 4
abbrev Pair := Colour × Colour

def worlds : Finset Pair := univ.filter (fun x => x.1 ≠ x.2)

def hits (x y : Pair) : ℕ :=
  (if x.1 = y.1 then 1 else 0) + (if x.2 = y.2 then 1 else 0)

def score {M : Type} (enc : Pair → M) (dec : M → Pair) : ℕ :=
  ∑ x ∈ worlds, hits x (dec (enc x))

theorem hits_le (x y : Pair) :
    hits x y ≤ 1 + (if y = x then 1 else 0) := by
  rcases x with ⟨a,b⟩
  rcases y with ⟨c,d⟩
  by_cases h : a = c
  · subst c
    by_cases k : b = d
    · subst d
      simp [hits]
    · simp [hits, k, Ne.symm k]
  · by_cases k : b = d
    · subst d
      simp [hits, h, Ne.symm h]
    · simp [hits, h, Ne.symm h, k, Ne.symm k]

-- At most one extra correct answer per distinct decoded pair.
theorem upper {M : Type} [Fintype M] (enc : Pair → M) (dec : M → Pair) :
    score enc dec ≤ worlds.card + Fintype.card M := by
  let exacts := worlds.filter (fun x => dec (enc x) = x)
  have incl : exacts ⊆ (univ : Finset M).image dec := by
    intro x hx
    have e : dec (enc x) = x := (mem_filter.mp hx).2
    exact mem_image.mpr ⟨enc x, mem_univ _, e⟩
  have bound : exacts.card ≤ Fintype.card M := by
    calc
      _ ≤ ((univ : Finset M).image dec).card := card_le_card incl
      _ ≤ (univ : Finset M).card := card_image_le
      _ = Fintype.card M := card_univ
  calc
    score enc dec ≤ ∑ x ∈ worlds, (1 + (if dec (enc x) = x then 1 else 0) : ℕ) := by
      unfold score
      exact sum_le_sum (fun x _ => hits_le x (dec (enc x)))
    _ = worlds.card + exacts.card := by
      rw [sum_add_distrib, ← Finset.sum_filter]
      simp [exacts]
    _ ≤ worlds.card + Fintype.card M := by omega

set_option maxHeartbeats 2000000
set_option maxRecDepth 8192

theorem twelve : worlds.card = 12 := by decide +kernel

-- Fixed-length three-bit messages allow at most eight distinct messages.
theorem three_bit_ceiling {M : Type} [Fintype M] (h : Fintype.card M ≤ 8)
    (enc : Pair → M) (dec : M → Pair) : score enc dec ≤ 20 := by
  have b := upper enc dec
  rw [twelve] at b
  omega

-- Fin 4 arithmetic is modulo four. Preserve the first colour and
-- discriminate two possible successors for the second.
abbrev Small := Fin 4 × Fin 2

def enc3 (x : Pair) : Small :=
  (x.1, if x.2 = x.1 + 1 then 0 else 1)

def dec3 (m : Small) : Pair :=
  (m.1, if m.2 = 0 then m.1 + 1 else m.1 + 2)

theorem three_bits_attained :
    Fintype.card Small = 8 ∧ score enc3 dec3 = 20 := by decide +kernel

theorem four_bits_attained :
    Fintype.card Pair = 16 ∧ score (id : Pair → Pair) id = 24 := by decide +kernel

-- Simple logical inequality: one guess cannot equal two distinct targets.
theorem changed_legend {α : Type} (x y guess : α) (h : x ≠ y) :
    ¬ (guess = x ∧ guess = y) := by
  rintro ⟨hx, hy⟩
  exact h (hx.symm.trans hy)

-- Equal views force a deterministic reader to give the same answer.
theorem equal_view_failure {World View Target : Type}
    (w1 w2 : World) (view : World → View) (target : World → Target)
    (reader : View → Target) (hv : view w1 = view w2)
    (ht : target w1 ≠ target w2) :
    reader (view w1) ≠ target w1 ∨ reader (view w2) ≠ target w2 := by
  by_cases h : reader (view w1) = target w1
  · right
    intro k
    exact ht (h.symm.trans ((congrArg reader hv).trans k))
  · exact Or.inl h

theorem four_message_ceiling {M : Type} [Fintype M] (h : Fintype.card M ≤ 4)
    (enc : Pair → M) (dec : M → Pair) : score enc dec ≤ 16 := by
  have b := upper enc dec
  rw [twelve] at b
  omega

-- The message ignores the second colour. A score of 16 alone therefore
-- cannot establish that the encoder binds the two colours together.
def firstOnly (x : Pair) : Colour := x.1

def guessSuccessor (a : Colour) : Pair := (a, a + 1)

theorem four_messages_attained :
    Fintype.card Colour = 4 ∧ score firstOnly guessSuccessor = 16 := by
  decide +kernel

theorem eleven_insufficient {M : Type} [Fintype M] (h : Fintype.card M ≤ 11)
    (enc : Pair → M) (dec : M → Pair) : score enc dec < 24 := by
  have b := upper enc dec
  rw [twelve] at b
  omega

-- A nonzero offset modulo four has three possibilities.
abbrev TwelveMessages := Fin 4 × Fin 3

def enc12 (x : Pair) : TwelveMessages :=
  (x.1, if x.2 = x.1 + 1 then 0 else if x.2 = x.1 + 2 then 1 else 2)

def dec12 (m : TwelveMessages) : Pair :=
  (m.1, m.1 + m.2.castSucc + 1)

theorem twelve_messages_attained :
    Fintype.card TwelveMessages = 12 ∧ score enc12 dec12 = 24 := by
  decide +kernel

-- Pack the original eight messages as twice the colour plus the bit.
-- Reserve message 8 for the one additional exact reconstruction.
def enc9 (x : Pair) : Fin 9 :=
  let m := enc3 x
  if x = (0, 3) then 8 else ⟨2 * m.1.val + m.2.val, by omega⟩

def dec9 (i : Fin 9) : Pair :=
  if h : i = 8 then (0, 3)
  else dec3 (⟨i.val / 2, by omega⟩, ⟨i.val % 2, by omega⟩)

theorem nine_messages_attained :
    Fintype.card (Fin 9) = 9 ∧ score enc9 dec9 = 21 := by
  decide +kernel

#print axioms hits_le
#print axioms upper
#print axioms twelve
#print axioms three_bit_ceiling
#print axioms three_bits_attained
#print axioms four_bits_attained
#print axioms changed_legend
#print axioms equal_view_failure
#print axioms four_message_ceiling
#print axioms four_messages_attained
#print axioms eleven_insufficient
#print axioms twelve_messages_attained
#print axioms nine_messages_attained

end StitchCapacity
