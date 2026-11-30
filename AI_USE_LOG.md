# AI-use log

## Tools used

- **Gemini:** Provided an initial VarQITE code example that I disagreed with.
- **Claude:** Helped me review the example, understand the math, debug the code, and check the results. I also used it for assistance with the tests and documentation.

- **ChatGPT:** Helped revise the report, organize the project files, and add and run the supplied-reference tests.

## Annotated prompting excerpt

I used the RACE prompting method (Role, Action, Context, and Expectation) to guide Claude in reviewing my implementation without automatically rewriting my code:

> **Role:**
> You are a Senior Quantum Software Engineer at BQP. You are acting as a constructive, detail-oriented technical mentor reviewing a candidate's project.
>
> **Action:**
> Review my attached implementation, test the logic and edge cases, and identify any bugs, inefficiencies, or conceptual errors. Do not rewrite my code automatically—instead, present your findings one by one so we can discuss them.
>
> **Context:**
> I am a prospective intern preparing a technical project demo for our interview/meeting next week. I want to make sure my code is accurate, well-structured, and ready to present, while ensuring I deeply understand every part of my implementation.
>
> **Expectation:**
> 1. **Flag & Explain:** Clearly point out anything that is wrong or suboptimal and explain *why* it is an issue.
> 2. **Interactive Debate:** Wait for my response before moving on. If I agree with your feedback, let me apply the fix myself. If I disagree or push back, explain your reasoning further so I can understand your perspective—and if my original approach turns out to be valid, acknowledge it.
> 3. **Final Polish:** Once we agree the implementation is solid, help me format and structure the code/output cleanly for a demo presentation.

### Annotations

- **Role:** I wanted Claude to review my project from the perspective of a quantum software engineer.
- **Action:** I wanted it to test my code and point out any issues instead of immediately rewriting it.
- **Context:** I explained what the project was for and why understanding the code was important to me.
- **Expectation:** I wanted to be able to disagree with Claude and discuss its reasoning so I didn't accept changes blindly or alter valid logic unnecessarily.

## How I checked the output

- The project has 34 tests that check the mesh, operator, classical solution, circuit, VarQITE, and cost model.
- I used the classical solution as a reference to check the VarQITE results.
- I included heat conservation checks to see if the results made sense physically.
- All 34 tests passed when the project was tested again before packaging (the full set of experiments was not rerun during packaging).

## Additional reference check

I initially overlooked the supplied reference package and implemented the mesh and operator from the brief. The implementation was later checked against the supplied package. Two additional tests compare the mesh, operators, initial state and all eight classical reference cases. All 36 tests passed with the package available. The full VarQITE sweep was not rerun.

## Disagreements

### 1. Mesh sizes and padding

Gemini gave me a code example that concluded VarQITE became unreliable at N = 25. I wasn't convinced by this conclusion because N = 16 was the only mesh size tested that didn't require qubit padding. I also found the example difficult to follow because it used one-liners and lacked comments.

I asked Claude to review the example because I wanted to understand whether the issue was with VarQITE itself or how the mesh was encoded. After reviewing the issue, I decided to use mesh sizes that were powers of two so I could compare the results without having to account for padding artifacts.

### 2. Heat conservation

Another issue I had with the initial example was that it lost about 80% of the total heat at N = 25. Since the shell is a closed surface, the classical solution should conserve total heat. I didn't think it made sense to trust the heat fraction without checking how much heat was actually being retained.

I included a heat conservation check in every run and compared the results with the classical solution. This helped me identify when the VarQITE results were unreliable rather than assuming that every result was valid.
