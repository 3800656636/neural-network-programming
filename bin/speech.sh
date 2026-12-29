set -eu
cd "$E3"
for step in voice_split voice_interact voice_self voice_extract voice_align voice_program voice_write voice_adapt_set voice_adapt; do
 echo "$(date -Iseconds) $step"; python "$step.py"
done
