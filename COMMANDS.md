# Quick Start

## Setup (Once)
```bash
# Build image (downloads models - takes 10-15 min)
make build

# Start container
make up
```

## Use
```bash
# Add audio files
cp your_audio.wav audio_samples/

# Analyze
make audio AUDIO=audio_samples/your_audio.wav
make text AUDIO=audio_samples/your_audio.wav
make both AUDIO=audio_samples/your_audio.wav

# Batch process
make batch-audio
make batch-text

# Shell access
make shell
```

## Commands
```bash
make build      # Build image
make up         # Start container
make down       # Stop container
make shell      # Open shell
make logs       # View logs
make clean      # Remove everything
make help       # Show all commands
```

That's it!