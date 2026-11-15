"""Chat with an offloaded MoE model in the terminal.

  python chat.py                              # find MoE models on your drives, pick one, chat
  python chat.py --store D:/store/qwen15moe   # skip the search
  python chat.py --help                       # all options

Same as `python main.py chat`. See moeprefetch/chat.py.
"""

from moeprefetch.chat import main

if __name__ == "__main__":
    main()
