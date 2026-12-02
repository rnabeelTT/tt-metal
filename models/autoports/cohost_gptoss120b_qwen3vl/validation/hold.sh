#!/bin/bash
# hold the chips lock until ~/cohost-g120-build/val/release exists
rm -f ~/cohost-g120-build/val/release; date > ~/cohost-g120-build/val/held
while [ ! -f ~/cohost-g120-build/val/release ]; do sleep 5; done
rm -f ~/cohost-g120-build/val/held
