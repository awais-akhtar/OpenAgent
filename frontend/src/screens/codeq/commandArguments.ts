/** Split a command into arguments without invoking a shell. */
export function commandArguments(command: string): string[] {
  const args: string[] = [];
  let current = '';
  let quote: "'" | '"' | null = null;
  let started = false;
  for (let index = 0; index < command.length; index += 1) {
    const char = command[index];
    if (quote) {
      if (char === '\\' && command[index + 1] === quote) {
        current += quote;
        index += 1;
      } else if (char === quote) {
        quote = null;
      } else {
        current += char;
      }
    } else if (char === "'" || char === '"') {
      quote = char;
      started = true;
    } else if (/\s/.test(char)) {
      if (started) {
        args.push(current);
        current = '';
        started = false;
      }
    } else {
      current += char;
      started = true;
    }
  }
  if (quote) throw new Error('The preview command has an unclosed quote.');
  if (started) args.push(current);
  if (!args.length || !args[0]) throw new Error('Enter a preview command.');
  return args;
}
