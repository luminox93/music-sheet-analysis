import re
import music21
from typing import List

# Import the actual regex from the app (simulated here for the test script)
chord_pattern = re.compile(r'^[A-G][b#]?(?:maj|min|m|M|dim|aug|sus|add|ø|Δ|alt)?(?:[\d\(\),#b\+alt|sus]+)?(?:\/[A-G][b#]?)?$')

def generate_chords_for_test():
    """Generates a variety of chord names using music21."""
    roots = ['C', 'C#', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
    # Common quality aliases that often appear in sheet music
    qualities = ['', 'm', 'maj', 'dim', 'aug', 'sus4', 'sus2', 'm7', 'maj7', '7', 'dim7', 'm7b5', 'add9', '6', '9', '11', '13']
    
    test_chords = []
    for root in roots:
        for q in qualities:
            chord_name = f"{root}{q}"
            test_chords.append(chord_name)
            
    # Add some complex ones manually that music21 handles but we want to ensure our regex hits
    complex_cases = [
        "C(9,#11)", "G7(b9)", "Amaj7(#11)", "Fm7(b5)", "C7alt", "D7sus4", "Ebmaj9", "Bø", "CΔ7"
    ]
    test_chords.extend(complex_cases)
    
    return list(set(test_chords))

def run_comprehensive_test():
    chords = generate_chords_for_test()
    passed = 0
    failed = []
    
    print(f"Running comprehensive chord regex test on {len(chords)} patterns...")
    
    for chord in chords:
        if chord_pattern.match(chord):
            passed += 1
        else:
            failed.append(chord)
            
    print(f"Test Results: {passed}/{len(chords)} passed.")
    
    if failed:
        print("\nFailed Chords:")
        for f in sorted(failed):
            print(f"  - {f}")
    else:
        print("\nAll generated chords matched the pattern successfully!")

if __name__ == "__main__":
    run_comprehensive_test()
