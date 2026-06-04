*** Settings ***
Library    Process

*** Test Cases ***
Railway Subtraction Test
    ${result}=    Run Process    python    calculator.py    stdin=A train has 50 coaches and 10 coaches are removed
    Should Contain    ${result.stdout}    Final Status: SUCCESS
    Should Contain    ${result.stdout}    Answer: 40

Guardian Division By Zero Test
    ${result}=    Run Process    python    calculator.py    stdin=divide 50 coaches by 0 platforms
    Should Contain    ${result.stdout}    Final Status: FAILED
    Should Contain    ${result.stdout}    division by zero