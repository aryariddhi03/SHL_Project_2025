from pathlib import Path


def print_header(fname):
    p = Path(fname)
    print(p, 'exists=', p.exists())
    if p.exists():
        with p.open('rb') as f:
            head = f.read(64)
        print('First 64 bytes:', head)


if __name__ == '__main__':
    print_header('audio_files/audio_173.wav')
    print_header('audio_files/audio_100.wav')
    print_header('audio_files/audio_1.wav')
